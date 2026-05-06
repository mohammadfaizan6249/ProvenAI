"""Phase 5 ablation engine and influence classification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import time
from pathlib import Path
from typing import Any

from provenai.attribution.citations import extract_citation_tags
from provenai.config.settings import load_settings
from provenai.models.llm import generate_answer
from provenai.pipelines.prompting import build_prompt


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def classify_resource(cited: bool, high_kl: bool) -> str:
    """Map citation and influence signals to the thesis verdict labels."""
    if cited and high_kl:
        return "Used"
    if cited and not high_kl:
        return "Hallucinated"
    if not cited and high_kl:
        return "Uncited-Influential"
    return "Low-Influence"


def normalized_text(text: str) -> str:
    """Lowercase and collapse whitespace for similarity checks."""
    return " ".join(text.lower().split())


def jaccard_similarity(a: str, b: str) -> float:
    """Compute token-set Jaccard similarity for answers."""
    a_tokens = set(normalized_text(a).split())
    b_tokens = set(normalized_text(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def answer_changed(full_answer: str, ablated_answer: str, threshold: float) -> bool:
    """Decide whether the ablated answer materially changed."""
    similarity = jaccard_similarity(full_answer, ablated_answer)
    return similarity < threshold


def influence_proxy_score(
    full_answer: str,
    ablated_answer: str,
    full_citations: list[str],
    ablated_citations: list[str],
) -> float:
    """Compute a KL-style influence proxy from answer and citation changes."""
    answer_similarity = jaccard_similarity(full_answer, ablated_answer)
    answer_shift = 1.0 - answer_similarity

    full_set = set(full_citations)
    ablated_set = set(ablated_citations)
    if full_set or ablated_set:
        citation_shift = 1.0 - (len(full_set & ablated_set) / len(full_set | ablated_set))
    else:
        citation_shift = 0.0

    return round((0.8 * answer_shift) + (0.2 * citation_shift), 4)


def run_single_ablation(
    example: dict[str, Any],
    full_report: dict[str, Any],
    removed_tag: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Rerun the answer path with one resource removed."""
    ablated_docs = [doc for doc in full_report["retrieved_docs"] if doc["tag"] != removed_tag]
    prompt = build_prompt(
        question=example["question"],
        retrieved_docs=ablated_docs,
        template_path=settings["inference"]["prompt_template"],
        doc_char_limit=int(settings["inference"]["prompt_doc_char_limit"]),
    )

    settings.setdefault("_runtime", {})
    settings["_runtime"]["prompt"] = prompt
    result = generate_answer(
        question=example["question"],
        retrieved_docs=ablated_docs,
        settings=settings,
        gold_example=example,
    )
    return {
        "removed_tag": removed_tag,
        "final_answer": result["final_answer"],
        "citations": result["citations"],
        "evidence_summary": result["evidence_summary"],
        "backend": result["backend"],
        "raw_model_output": result.get("raw_model_output"),
    }


def build_ablation_report(
    phase3_report: dict[str, Any],
    settings: dict[str, Any],
    max_docs_override: int | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Run local ablations and summarize resource influence."""
    processed_dir = Path(settings["paths"]["processed_data_dir"])
    variant = settings["project"]["dataset_variant"]
    split = phase3_report["split"]
    examples_path = processed_dir / f"hotpotqa_{variant}_{split}_examples.jsonl"
    example = _load_example_by_id(examples_path, phase3_report["example_id"])

    full_answer = phase3_report["final_answer"]
    full_citations = list(phase3_report["citations"])
    threshold = float(settings["evaluation"]["answer_change_threshold"])

    ablation_rows = []
    configured_max_docs = (
        max_docs_override
        if max_docs_override is not None
        else int(settings["ablation"]["max_docs_per_query"])
    )
    max_docs = min(configured_max_docs, len(phase3_report["retrieved_docs"]))
    documents = phase3_report["retrieved_docs"][:max_docs]
    batch_size = max(1, int(settings["ablation"].get("batch_size", max_docs or 1)))
    configured_workers = max(1, int(settings["ablation"].get("parallel_workers", 1)))
    parallel_workers = _resolve_ablation_parallel_workers(settings, configured_workers)

    _report_progress(
        progress_callback,
        (
            f"Starting ablation for {len(documents)} documents "
            f"(batch_size={batch_size}, workers={parallel_workers})"
        ),
    )

    ablation_rows = _execute_ablation_jobs(
        documents=documents,
        worker_fn=lambda document: _build_ablation_row(
            document=document,
            example=example,
            phase3_report=phase3_report,
            full_answer=full_answer,
            full_citations=full_citations,
            threshold=threshold,
            settings=settings,
        ),
        batch_size=batch_size,
        max_workers=parallel_workers,
        progress_callback=progress_callback,
    )

    scores = [row["influence_proxy_score"] for row in ablation_rows]
    if scores:
        sorted_scores = sorted(scores)
        midpoint = len(sorted_scores) // 2
        median_score = (
            sorted_scores[midpoint]
            if len(sorted_scores) % 2 == 1
            else (sorted_scores[midpoint - 1] + sorted_scores[midpoint]) / 2
        )
    else:
        median_score = 0.0
    threshold_score = max(median_score, float(settings["ablation"]["kl_floor"]))

    verdict_counts = {
        "Used": 0,
        "Hallucinated": 0,
        "Uncited-Influential": 0,
        "Low-Influence": 0,
    }
    for row in ablation_rows:
        high_kl = row["influence_proxy_score"] >= threshold_score
        verdict = classify_resource(cited=row["cited"], high_kl=high_kl)
        row["high_influence"] = high_kl
        row["verdict"] = verdict
        verdict_counts[verdict] += 1

    return {
        "phase": "phase5",
        "example_id": phase3_report["example_id"],
        "question": phase3_report["question"],
        "backend": phase3_report["backend"],
        "model_name": phase3_report.get("model_name"),
        "full_answer": phase3_report["final_answer"],
        "full_citations": full_citations,
        "scoring_method": "influence_proxy",
        "scoring_note": (
            "This local Phase 5 run uses an answer/citation-change influence proxy in place of "
            "true token-level KL divergence because MLX generation does not expose token "
            "probabilities in this pipeline."
        ),
        "execution": {
            "batch_size": batch_size,
            "parallel_workers": parallel_workers,
        },
        "trace_map_summary": phase3_report.get("trace_map", {}).get("summary", {}),
        "answer_resource_lineage": phase3_report.get("answer_resource_lineage", []),
        "threshold_score": round(threshold_score, 4),
        "ablation_rows": ablation_rows,
        "summary": {
            "documents_tested": len(ablation_rows),
            "verdict_counts": verdict_counts,
            "mean_influence_proxy_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        },
    }


def _load_example_by_id(path: Path, example_id: str) -> dict[str, Any]:
    """Load one processed example by id from JSONL."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["example_id"] == example_id:
                return row
    raise KeyError(f"Could not find example_id {example_id} in {path}")


def _build_ablation_row(
    document: dict[str, Any],
    example: dict[str, Any],
    phase3_report: dict[str, Any],
    full_answer: str,
    full_citations: list[str],
    threshold: float,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Run and score one ablation job."""
    ablated = run_single_ablation(
        example=example,
        full_report=phase3_report,
        removed_tag=document["tag"],
        settings=deepcopy(settings),
    )
    score = influence_proxy_score(
        full_answer=full_answer,
        ablated_answer=ablated["final_answer"],
        full_citations=full_citations,
        ablated_citations=ablated["citations"],
    )
    changed = answer_changed(full_answer, ablated["final_answer"], threshold)
    cited = document["tag"] in full_citations
    return {
        "tag": document["tag"],
        "title": document["title"],
        "resource_uuid": document.get("resource_uuid"),
        "resource_uri": document.get("resource_uri"),
        "trace_tag": document.get("trace_tag"),
        "cited": cited,
        "full_supporting_fact_hit": bool(document.get("supporting_fact_hits", 0)),
        "ablated_answer": ablated["final_answer"],
        "ablated_citations": ablated["citations"],
        "answer_changed": changed,
        "influence_proxy_score": score,
        "backend": ablated["backend"],
        "related_resources": document.get("related_resources", []),
    }


def _execute_ablation_jobs(
    documents: list[dict[str, Any]],
    worker_fn: Any,
    batch_size: int,
    max_workers: int,
    progress_callback: Any | None = None,
) -> list[dict[str, Any]]:
    """Execute ablation jobs in batches while preserving the original document order."""
    total = len(documents)
    if total == 0:
        return []

    rows: list[dict[str, Any]] = []
    processed = 0
    total_batches = (total + batch_size - 1) // batch_size

    for batch_index, start in enumerate(range(0, total, batch_size), start=1):
        batch = documents[start : start + batch_size]
        ordered_rows: dict[int, dict[str, Any]] = {}
        if max_workers > 1 and len(batch) > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(batch))) as executor:
                future_map = {
                    executor.submit(worker_fn, document): position
                    for position, document in enumerate(batch)
                }
                for future in as_completed(future_map):
                    ordered_rows[future_map[future]] = future.result()
        else:
            for position, document in enumerate(batch):
                ordered_rows[position] = worker_fn(document)

        batch_rows = [ordered_rows[position] for position in sorted(ordered_rows)]
        rows.extend(batch_rows)
        processed += len(batch_rows)
        _report_progress(
            progress_callback,
            (
                f"Ablation progress: {processed}/{total} docs processed "
                f"(batch {batch_index}/{total_batches}, workers={max_workers})"
            ),
        )
    return rows


def _resolve_ablation_parallel_workers(settings: dict[str, Any], configured_workers: int) -> int:
    """Pick a safe ablation worker count for the active inference backend."""
    backend = str(settings["inference"]["backend"])
    if backend == "mlx":
        return 1
    return max(1, configured_workers)


def _report_progress(progress_callback: Any | None, message: str) -> None:
    """Emit a progress update when a callback is available."""
    if progress_callback is not None:
        progress_callback(message)


def main() -> None:
    """Run the Phase 5 ablation workflow against the latest Phase 3 report."""
    settings = load_settings()
    reports_dir = Path(settings["paths"]["reports_dir"])
    phase3_report = load_json(reports_dir / "phase3" / "latest_report.json")
    phase5_dir = reports_dir / "phase5"
    phase5_dir.mkdir(parents=True, exist_ok=True)

    def log_progress(message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)

    report = build_ablation_report(
        phase3_report=phase3_report,
        settings=settings,
        progress_callback=log_progress,
    )
    latest_path = phase5_dir / "latest_ablation.json"
    per_example_path = phase5_dir / f"{report['example_id']}.json"
    write_json(latest_path, report)
    write_json(per_example_path, report)

    print("Phase 5 ablation complete")
    print(f"  - example_id: {report['example_id']}")
    print(f"  - scoring_method: {report['scoring_method']}")
    print(
        "  - execution:",
        f"batch_size={report['execution']['batch_size']}, "
        f"workers={report['execution']['parallel_workers']}",
    )
    print(f"  - threshold_score: {report['threshold_score']:.4f}")
    for verdict, count in report["summary"]["verdict_counts"].items():
        print(f"  - {verdict}: {count}")
    print(f"  - report: {latest_path}")
