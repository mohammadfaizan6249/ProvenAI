"""Phase 6 experiment runner and aggregate reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from provenai.ablation.engine import build_ablation_report
from provenai.attribution.citation_audit import audit_report
from provenai.config.settings import apply_runtime_overrides, load_settings
from provenai.mcp.lineage import build_trace_map
from provenai.models.llm import generate_answer
from provenai.pipelines.context_builder import get_phase3_context
from provenai.pipelines.prompting import build_prompt
from provenai.retrieval.corpus import load_jsonl


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def build_phase3_report(
    example: dict[str, Any],
    settings: dict[str, Any],
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Phase 3-style report for one example."""
    return _build_phase3_report_from_example(example, settings, runtime_overrides=runtime_overrides)


def build_open_query_report(
    question: str,
    settings: dict[str, Any],
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Phase 3-style report for a free-text open-book question."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question must not be empty.")

    query_example = {
        "example_id": _make_open_query_id(clean_question),
        "question": clean_question,
        "answer": "",
        "split": "open_query",
        "supporting_fact_titles": [],
        "evidence_documents": [],
    }
    return _build_phase3_report_from_example(
        query_example,
        settings,
        query_mode="open_query",
        runtime_overrides=runtime_overrides,
    )


def _build_phase3_report_from_example(
    example: dict[str, Any],
    settings: dict[str, Any],
    query_mode: str = "dataset_example",
    runtime_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Phase 3 report from either a dataset example or a free-text query."""
    run_settings = apply_runtime_overrides(settings, runtime_overrides)
    retrieved_docs = get_phase3_context(example, run_settings)
    prompt = build_prompt(
        question=example["question"],
        retrieved_docs=retrieved_docs,
        template_path=run_settings["inference"]["prompt_template"],
        doc_char_limit=int(run_settings["inference"]["prompt_doc_char_limit"]),
    )
    run_settings.setdefault("_runtime", {})
    run_settings["_runtime"]["prompt"] = prompt
    answer = generate_answer(
        question=example["question"],
        retrieved_docs=retrieved_docs,
        settings=run_settings,
        gold_example=example,
    )

    report = {
        "phase": "phase3",
        "dataset_variant": run_settings["project"]["dataset_variant"],
        "split": example.get("split", run_settings["evaluation"]["experiment_split"]),
        "query_mode": query_mode,
        "context_transport": (
            "mcp" if run_settings.get("mcp", {}).get("use_for_phase3_context", False) else "local"
        ),
        "example_id": example["example_id"],
        "question": example["question"],
        "gold_answer": example.get("answer", ""),
        "backend": answer["backend"],
        "reasoning_chain": answer.get("reasoning_chain", []),
        "final_answer": answer["final_answer"],
        "citations": answer["citations"],
        "evidence_summary": answer["evidence_summary"],
        "retrieved_docs": retrieved_docs,
        "supporting_fact_titles": example.get("supporting_fact_titles", []),
    }
    trace_map = build_trace_map(
        question=example["question"],
        final_answer=answer["final_answer"],
        citations=answer["citations"],
        retrieved_docs=retrieved_docs,
        reasoning_chain=answer.get("reasoning_chain", []),
        evidence_summary=answer["evidence_summary"],
    )
    report["answer_resource_lineage"] = trace_map["answer_resource_lineage"]
    report["trace_map"] = trace_map
    if "raw_model_output" in answer:
        report["raw_model_output"] = answer["raw_model_output"]
    if "model_name" in answer:
        report["model_name"] = answer["model_name"]
    if run_settings["inference"]["include_prompt_in_report"]:
        report["prompt"] = prompt
    report["runtime_overrides"] = runtime_overrides or {}
    return report


def _make_open_query_id(question: str) -> str:
    """Create a stable synthetic id for ad hoc questions."""
    digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:12]
    return f"open_query_{digest}"


def load_experiment_examples(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Load the configured evaluation subset."""
    processed_dir = Path(settings["paths"]["processed_data_dir"])
    variant = settings["project"]["dataset_variant"]
    source = settings["evaluation"]["experiment_source"]
    split = settings["evaluation"]["experiment_split"]

    if source == "dev_small":
        examples = load_jsonl(processed_dir / f"hotpotqa_{variant}_dev_small.jsonl")
    elif source == "split":
        examples = load_jsonl(processed_dir / f"hotpotqa_{variant}_{split}_examples.jsonl")
    else:
        raise ValueError(f"Unsupported experiment_source: {source}")

    limit = int(settings["evaluation"]["experiment_limit"])
    return examples[:limit] if limit > 0 else examples


def extract_answer_label(text: str) -> str:
    """Extract a normalized label for simple answer-accuracy checks."""
    lowered = normalize_answer_text(text)
    if lowered.startswith("yes"):
        return "yes"
    if lowered.startswith("no"):
        return "no"
    if re.search(r"\b(true|correct)\b", lowered):
        return "yes"
    if re.search(r"\b(false|incorrect)\b", lowered):
        return "no"
    affirmative_patterns = (
        "same nationality",
        "same neighborhood",
        "same location",
        "same city",
        "same country",
        "same place",
        "of the same",
        "both are",
        "both were",
        "located in the same",
    )
    negative_patterns = (
        "not the same",
        "different nationality",
        "different neighborhood",
        "different location",
        "different city",
        "different country",
        "different place",
        "are not",
        "were not",
        "located in different",
    )
    if any(pattern in lowered for pattern in negative_patterns):
        return "no"
    if any(pattern in lowered for pattern in affirmative_patterns):
        return "yes"
    return lowered


def normalize_answer_text(text: str) -> str:
    """Normalize an answer for lightweight correctness checks."""
    without_citations = re.sub(r"\[R\d+\]", " ", text)
    lowered = without_citations.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return " ".join(lowered.split())


def answer_is_correct(gold_answer: str, final_answer: str) -> bool:
    """Check correctness with a lightweight normalized comparison."""
    gold = extract_answer_label(gold_answer)
    predicted = extract_answer_label(final_answer)
    if gold == predicted:
        return True
    if gold in {"yes", "no"}:
        return predicted.startswith(gold)
    if gold and gold in predicted:
        return True
    return False


def aggregate_results(example_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Phase 3/4/5 metrics across examples."""
    total = len(example_results)
    if total == 0:
        return {
            "examples": 0,
            "answer_accuracy": 0.0,
            "mean_fidelity_score": 0.0,
            "mean_exact_f1": 0.0,
            "mean_semantic_f1": 0.0,
            "mean_influence_proxy_score": 0.0,
            "verdict_counts": {},
        }

    answer_accuracy = sum(result["answer_correct"] for result in example_results) / total
    mean_fidelity_score = sum(result["phase4"]["fidelity_score"] for result in example_results) / total
    mean_exact_f1 = sum(result["phase4"]["metrics"]["exact_f1"] for result in example_results) / total
    mean_semantic_f1 = (
        sum(result["phase4"]["metrics"]["semantic_f1"] for result in example_results) / total
    )
    phase5_results = [result["phase5"] for result in example_results if result["phase5"] is not None]
    mean_influence_proxy_score = (
        sum(result["summary"]["mean_influence_proxy_score"] for result in phase5_results)
        / len(phase5_results)
        if phase5_results
        else 0.0
    )

    verdict_counts: dict[str, int] = {}
    for result in phase5_results:
        for verdict, count in result["summary"]["verdict_counts"].items():
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + count

    return {
        "examples": total,
        "answer_accuracy": round(answer_accuracy, 4),
        "mean_fidelity_score": round(mean_fidelity_score, 4),
        "mean_exact_f1": round(mean_exact_f1, 4),
        "mean_semantic_f1": round(mean_semantic_f1, 4),
        "mean_influence_proxy_score": round(mean_influence_proxy_score, 4),
        "verdict_counts": verdict_counts,
    }


def run_phase6_experiment(settings: dict[str, Any]) -> dict[str, Any]:
    """Run batched evaluation over the configured example set."""
    examples = load_experiment_examples(settings)
    example_results = []
    evaluation_max_docs = int(
        settings["ablation"].get(
            "evaluation_max_docs_per_query",
            settings["ablation"]["max_docs_per_query"],
        )
    )
    include_ablation = bool(settings["evaluation"].get("include_ablation_in_evaluation", False))

    total_examples = len(examples)
    for index, example in enumerate(examples, start=1):
        print(f"[Phase 6] Running example {index}/{total_examples}: {example['example_id']}")
        phase3 = build_phase3_report(example, settings)
        phase4 = audit_report(
            phase3,
            semantic_threshold=float(settings["evaluation"]["semantic_similarity_threshold"]),
            use_semantic_attribution=bool(settings["evaluation"].get("use_semantic_attribution", True)),
        )
        phase5 = (
            build_ablation_report(
                phase3_report=phase3,
                settings=settings,
                max_docs_override=evaluation_max_docs,
            )
            if include_ablation
            else None
        )
        example_results.append(
            {
                "example_id": example["example_id"],
                "question": example["question"],
                "gold_answer": example["answer"],
                "final_answer": phase3["final_answer"],
                "answer_correct": answer_is_correct(example["answer"], phase3["final_answer"]),
                "phase3": {
                    "backend": phase3["backend"],
                    "citations": phase3["citations"],
                },
                "phase4": {
                    "verdict": phase4["verdict"],
                    "fidelity_score": phase4["fidelity_score"],
                    "fidelity_score_percent": phase4["fidelity_score_percent"],
                    "fidelity_scoring_mode": phase4["fidelity_scoring_mode"],
                    "metrics": phase4["metrics"],
                    "unsupported_citation_tags": phase4["unsupported_citation_tags"],
                    "missed_supporting_titles": phase4["missed_supporting_titles"],
                },
                "phase5": (
                    {
                        "summary": phase5["summary"],
                        "threshold_score": phase5["threshold_score"],
                    }
                    if phase5 is not None
                    else None
                ),
            }
        )

    aggregate = aggregate_results(example_results)
    return {
        "phase": "phase6",
        "dataset_variant": settings["project"]["dataset_variant"],
        "experiment_split": settings["evaluation"]["experiment_split"],
        "experiment_source": settings["evaluation"]["experiment_source"],
        "experiment_limit": int(settings["evaluation"]["experiment_limit"]),
        "include_ablation_in_evaluation": include_ablation,
        "evaluation_max_docs_per_query": evaluation_max_docs,
        "aggregate": aggregate,
        "examples": example_results,
    }


def main() -> None:
    """Run Phase 6 evaluation and write the aggregate summary."""
    parser = argparse.ArgumentParser(description="Run the ProvenAI Phase 6 evaluation.")
    parser.add_argument("--limit", type=int, help="Override evaluation.experiment_limit.")
    parser.add_argument("--source", type=str, help="Override evaluation.experiment_source.")
    parser.add_argument("--split", type=str, help="Override evaluation.experiment_split.")
    parser.add_argument("--backend", type=str, help="Override inference.backend.")
    parser.add_argument(
        "--output-name",
        type=str,
        help="Optional output filename inside reports/phase6, e.g. latest_evaluation_5.json",
    )
    args = parser.parse_args()

    settings = load_settings()
    runtime_overrides: dict[str, Any] = {}
    evaluation_overrides: dict[str, Any] = {}
    inference_overrides: dict[str, Any] = {}
    if args.limit is not None:
        evaluation_overrides["experiment_limit"] = args.limit
    if args.source:
        evaluation_overrides["experiment_source"] = args.source
    if args.split:
        evaluation_overrides["experiment_split"] = args.split
    if args.backend:
        inference_overrides["backend"] = args.backend
    if evaluation_overrides:
        runtime_overrides["evaluation"] = evaluation_overrides
    if inference_overrides:
        runtime_overrides["inference"] = inference_overrides

    run_settings = apply_runtime_overrides(settings, runtime_overrides or None)
    report = run_phase6_experiment(run_settings)
    phase6_dir = Path(settings["paths"]["reports_dir"]) / "phase6"
    phase6_dir.mkdir(parents=True, exist_ok=True)
    latest_path = phase6_dir / (args.output_name or "latest_evaluation.json")
    write_json(latest_path, report)

    print("Phase 6 evaluation complete")
    print(f"  - examples: {report['aggregate']['examples']}")
    print(f"  - answer_accuracy: {report['aggregate']['answer_accuracy']:.4f}")
    print(f"  - mean_fidelity_score: {report['aggregate']['mean_fidelity_score']:.4f}")
    print(f"  - mean_exact_f1: {report['aggregate']['mean_exact_f1']:.4f}")
    print(f"  - mean_semantic_f1: {report['aggregate']['mean_semantic_f1']:.4f}")
    print(
        "  - mean_influence_proxy_score:",
        f"{report['aggregate']['mean_influence_proxy_score']:.4f}",
    )
    print(f"  - report: {latest_path}")
