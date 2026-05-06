"""Citation auditing and attribution-fidelity scoring for Phase 4."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from provenai.mcp.lineage import build_mcp_attribution_summary


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def classify_citation_alignment(cited_tags: list[str], retrieved_tags: list[str]) -> dict[str, Any]:
    """Return overlap and unsupported-citation summaries."""
    cited = set(cited_tags)
    retrieved = set(retrieved_tags)
    return {
        "cited_count": len(cited),
        "retrieved_count": len(retrieved),
        "supported_citations": sorted(cited & retrieved),
        "unsupported_citations": sorted(cited - retrieved),
    }


def build_tag_to_document(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map citation tags like `R0` to retrieved document payloads."""
    return {doc["tag"]: doc for doc in report["retrieved_docs"]}


def normalize_text(text: str) -> str:
    """Normalize text for rough semantic/title matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(cleaned.split())


def token_set(text: str) -> set[str]:
    """Convert text into a simple token set."""
    return set(normalize_text(text).split())


def jaccard_similarity(a: str, b: str) -> float:
    """Compute a simple token-set Jaccard similarity."""
    a_tokens = token_set(a)
    b_tokens = token_set(b)
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    return intersection / union if union else 0.0


def audit_report(
    report: dict[str, Any],
    semantic_threshold: float = 0.34,
    use_semantic_attribution: bool = True,
) -> dict[str, Any]:
    """Audit one Phase 3 report against supporting-fact titles."""
    tag_map = build_tag_to_document(report)
    cited_tags = list(report.get("citations", []))
    retrieved_tags = [doc["tag"] for doc in report["retrieved_docs"]]
    supporting_titles = list(report.get("supporting_fact_titles", []))

    alignment = classify_citation_alignment(cited_tags, retrieved_tags)

    cited_documents = []
    exact_supported_titles = set()
    semantic_supported_titles = set()
    unsupported_citation_tags = []

    for tag in cited_tags:
        document = tag_map.get(tag)
        if not document:
            unsupported_citation_tags.append(tag)
            continue

        title = document["title"]
        exact_matches = [gold for gold in supporting_titles if normalize_text(gold) == normalize_text(title)]
        best_semantic_title = None
        best_semantic_score = 0.0
        for gold in supporting_titles:
            score = jaccard_similarity(title, gold)
            if score > best_semantic_score:
                best_semantic_score = score
                best_semantic_title = gold

        exact_supported = bool(exact_matches)
        semantic_supported = best_semantic_score >= semantic_threshold
        if exact_supported:
            exact_supported_titles.update(exact_matches)
        if semantic_supported and best_semantic_title:
            semantic_supported_titles.add(best_semantic_title)
        if not exact_supported and not semantic_supported:
            unsupported_citation_tags.append(tag)

        cited_documents.append(
            {
                "tag": tag,
                "title": title,
                "resource_uuid": document.get("resource_uuid"),
                "resource_uri": document.get("resource_uri"),
                "trace_tag": document.get("trace_tag"),
                "exact_supported": exact_supported,
                "semantic_supported": semantic_supported,
                "best_semantic_title": best_semantic_title,
                "best_semantic_score": round(best_semantic_score, 4),
            }
        )

    exact_precision = len(exact_supported_titles) / len(cited_tags) if cited_tags else 0.0
    exact_recall = len(exact_supported_titles) / len(supporting_titles) if supporting_titles else 0.0
    semantic_precision = len(semantic_supported_titles) / len(cited_tags) if cited_tags else 0.0
    semantic_recall = len(semantic_supported_titles) / len(supporting_titles) if supporting_titles else 0.0
    exact_f1 = f1_score(exact_precision, exact_recall)
    semantic_f1 = f1_score(semantic_precision, semantic_recall)
    selected_fidelity = semantic_f1 if use_semantic_attribution else exact_f1

    missed_supporting_titles = sorted(set(supporting_titles) - semantic_supported_titles)

    return {
        "phase": "phase4",
        "example_id": report["example_id"],
        "question": report["question"],
        "backend": report["backend"],
        "model_name": report.get("model_name"),
        "final_answer": report["final_answer"],
        "citations": cited_tags,
        "supporting_fact_titles": supporting_titles,
        "alignment": alignment,
        "cited_documents": cited_documents,
        "metrics": {
            "exact_precision": round(exact_precision, 4),
            "exact_recall": round(exact_recall, 4),
            "exact_f1": round(exact_f1, 4),
            "semantic_precision": round(semantic_precision, 4),
            "semantic_recall": round(semantic_recall, 4),
            "semantic_f1": round(semantic_f1, 4),
            "fidelity_score": round(selected_fidelity, 4),
            "fidelity_score_percent": round(selected_fidelity * 100, 2),
            "fidelity_scoring_mode": "semantic" if use_semantic_attribution else "exact",
            "unsupported_citation_rate": round(
                len(set(unsupported_citation_tags)) / len(cited_tags), 4
            )
            if cited_tags
            else 0.0,
        },
        "fidelity_score": round(selected_fidelity, 4),
        "fidelity_score_percent": round(selected_fidelity * 100, 2),
        "fidelity_scoring_mode": "semantic" if use_semantic_attribution else "exact",
        "unsupported_citation_tags": sorted(set(unsupported_citation_tags)),
        "missed_supporting_titles": missed_supporting_titles,
        "semantic_threshold": semantic_threshold,
        "answer_resource_lineage": report.get("answer_resource_lineage", []),
        "trace_map_summary": report.get("trace_map", {}).get("summary", {}),
        "mcp_attribution": build_mcp_attribution_summary(
            report.get("answer_resource_lineage", []),
            sorted(set(unsupported_citation_tags)),
        ),
        "verdict": build_audit_verdict(
            unsupported_citation_tags=unsupported_citation_tags,
            missed_supporting_titles=missed_supporting_titles,
        ),
    }


def f1_score(precision: float, recall: float) -> float:
    """Compute F1 safely."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def build_audit_verdict(
    unsupported_citation_tags: list[str],
    missed_supporting_titles: list[str],
) -> str:
    """Summarize audit quality in one label."""
    if not unsupported_citation_tags and not missed_supporting_titles:
        return "faithful"
    if unsupported_citation_tags and missed_supporting_titles:
        return "mixed"
    if unsupported_citation_tags:
        return "over-cited"
    return "under-cited"
