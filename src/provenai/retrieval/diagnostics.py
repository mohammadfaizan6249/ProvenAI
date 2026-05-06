"""Retrieval diagnostics for Phase 2."""

from __future__ import annotations

from typing import Any


def compute_supporting_fact_title_recall(
    queries: list[dict[str, Any]],
    retrieved_titles: list[list[str]],
) -> dict[str, Any]:
    """Compute exact-title recall of supporting facts in top-k retrieval."""
    recalls = []
    hit_count = 0

    for query, titles in zip(queries, retrieved_titles):
        gold = set(query["supporting_fact_titles"])
        if not gold:
            recalls.append(0.0)
            continue
        hits = len(gold & set(titles))
        recall = hits / len(gold)
        recalls.append(recall)
        if hits > 0:
            hit_count += 1

    if not recalls:
        return {"mean_supporting_fact_title_recall": 0.0, "hit_rate": 0.0}

    return {
        "mean_supporting_fact_title_recall": sum(recalls) / len(recalls),
        "hit_rate": hit_count / len(recalls),
    }
