"""Query-time retrieval helpers for the Phase 3 QA pipeline."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from provenai.retrieval.corpus import (
    fetch_sqlite_corpus_rows,
    fetch_sqlite_lexical_matches,
    fetch_sqlite_title_matches,
    load_jsonl,
)
from provenai.retrieval.embeddings import build_embedder


_SEARCH_ASSET_CACHE: dict[tuple[str, str, str], dict[str, Any]] = {}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "held",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
}


def load_phase2_corpus(index_dir: Path, variant: str, backend: str) -> list[dict[str, Any]]:
    """Load the canonical retrieval corpus produced in Phase 2."""
    return load_jsonl(index_dir / f"hotpotqa_{variant}_{backend}_corpus.jsonl")


def search_index(question: str, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Retrieve top-k documents for a question from the Phase 2 FAISS index."""
    import faiss
    import numpy as np

    variant = settings["project"]["dataset_variant"]
    backend = settings["retrieval"]["embedding_backend"]
    index_dir = Path(settings["paths"]["index_dir"])
    cache_key = (str(index_dir.resolve()), variant, backend)
    assets = _SEARCH_ASSET_CACHE.get(cache_key)
    if assets is None:
        sqlite_path = index_dir / f"hotpotqa_{variant}_{backend}_corpus.sqlite"
        assets = {
            "index": faiss.read_index(str(index_dir / f"hotpotqa_{variant}_{backend}.faiss")),
            "sqlite_path": sqlite_path if sqlite_path.exists() else None,
            "corpus": None,
        }
        if assets["sqlite_path"] is None:
            assets["corpus"] = load_phase2_corpus(index_dir=index_dir, variant=variant, backend=backend)
        _SEARCH_ASSET_CACHE[cache_key] = assets
    index = assets["index"]

    embedder = build_embedder(
        backend=backend,
        hashing_features=settings["retrieval"]["hashing_features"],
        model_name=settings["models"].get("embedding_model_name"),
        batch_size=int(settings["retrieval"].get("batch_size", 32)),
    )
    top_k = int(settings["retrieval"]["top_k"])
    dense_candidate_k = max(top_k * 4, 20)
    query_vector = embedder.encode([question]).astype(np.float32)
    scores, indices = index.search(query_vector, dense_candidate_k)
    dense_candidates = [
        (int(idx), rank, float(score))
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]))
        if int(idx) >= 0
    ]

    lexical_candidates: list[int] = []
    exact_title_matches: list[int] = []
    if assets["sqlite_path"] is not None:
        phrases = _extract_title_like_phrases(question)
        exact_title_matches = fetch_sqlite_title_matches(
            assets["sqlite_path"],
            phrases,
            limit=max(top_k * 2, 6),
        )
        lexical_query = _build_lexical_query(question, phrases)
        lexical_candidates = fetch_sqlite_lexical_matches(
            assets["sqlite_path"],
            lexical_query,
            limit=max(top_k * 3, 10),
        )

    ranked_row_indices = _rank_hybrid_candidates(
        question=question,
        dense_candidates=dense_candidates,
        lexical_candidates=lexical_candidates,
        exact_title_matches=exact_title_matches,
        limit=top_k,
    )
    row_indices = ranked_row_indices
    if assets["sqlite_path"] is not None:
        fetched_rows = fetch_sqlite_corpus_rows(assets["sqlite_path"], row_indices)
        corpus_by_index = {
            row_index: row for row_index, row in zip(row_indices, fetched_rows)
        }
    else:
        corpus = assets["corpus"]
        corpus_by_index = {row_index: corpus[row_index] for row_index in row_indices}

    results = []
    combined_scores = _combined_score_map(
        question=question,
        dense_candidates=dense_candidates,
        lexical_candidates=lexical_candidates,
        exact_title_matches=exact_title_matches,
    )
    for rank, row_index in enumerate(row_indices):
        if row_index not in corpus_by_index:
            continue
        document = corpus_by_index[row_index]
        results.append(
            {
                "tag": f"R{rank}",
                "rank": rank,
                "score": float(combined_scores.get(row_index, 0.0)),
                "corpus_id": document["corpus_id"],
                "title": document["title"],
                "text": document["text"],
                "sentence_count": document["sentence_count"],
                "supporting_fact_hits": document["supporting_fact_hits"],
                "source_example_ids": document["source_example_ids"],
            }
        )

    return results


def _extract_title_like_phrases(question: str) -> list[str]:
    """Extract title-like capitalized phrases from a question."""
    phrases: list[str] = []
    for quoted in re.findall(r'"([^"]+)"', question):
        normalized = quoted.strip().lower()
        if normalized:
            phrases.append(normalized)

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'&.-]*", question)
    current: list[str] = []
    for token in tokens:
        if token[:1].isupper():
            current.append(token)
            continue
        if len(current) >= 2:
            phrases.append(" ".join(current).strip().lower())
        current = []
    if len(current) >= 2:
        phrases.append(" ".join(current).strip().lower())

    cleaned = []
    seen: set[str] = set()
    for phrase in phrases:
        phrase = re.sub(r"^(the|a|an)\s+", "", phrase).strip()
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        cleaned.append(phrase)
    return cleaned


def _extract_keywords(question: str) -> list[str]:
    """Extract significant keywords from a natural-language query."""
    tokens = re.findall(r"[a-z0-9]+", question.lower())
    seen: set[str] = set()
    keywords: list[str] = []
    for token in tokens:
        if len(token) < 3 or token in _STOPWORDS or token in seen:
            continue
        seen.add(token)
        keywords.append(token)
    return keywords


def _build_lexical_query(question: str, phrases: list[str]) -> str:
    """Build an FTS query that emphasizes titles and core keywords."""
    parts: list[str] = []
    for phrase in phrases[:3]:
        if " " in phrase:
            parts.append(f'"{phrase}"')
        else:
            parts.append(phrase)
    for keyword in _extract_keywords(question)[:6]:
        parts.append(keyword)
    deduped: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part in seen:
            continue
        seen.add(part)
        deduped.append(part)
    return " OR ".join(deduped)


def _rank_hybrid_candidates(
    question: str,
    dense_candidates: list[tuple[int, int, float]],
    lexical_candidates: list[int],
    exact_title_matches: list[int],
    limit: int,
) -> list[int]:
    """Merge dense, lexical, and exact-title candidates into one ranked list."""
    combined_scores = _combined_score_map(
        question=question,
        dense_candidates=dense_candidates,
        lexical_candidates=lexical_candidates,
        exact_title_matches=exact_title_matches,
    )
    ranked = sorted(
        combined_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return [row_index for row_index, _ in ranked[:limit]]


def _combined_score_map(
    question: str,
    dense_candidates: list[tuple[int, int, float]],
    lexical_candidates: list[int],
    exact_title_matches: list[int],
) -> dict[int, float]:
    """Assign a hybrid retrieval score to each candidate row."""
    dense_count = max(len(dense_candidates), 1)
    lexical_count = max(len(lexical_candidates), 1)
    scores: dict[int, float] = {}

    for row_index, rank, score in dense_candidates:
        dense_rank_score = (dense_count - rank) / dense_count
        dense_value = max(score, 0.0)
        scores[row_index] = scores.get(row_index, 0.0) + (0.55 * dense_rank_score) + (0.20 * dense_value)

    for rank, row_index in enumerate(lexical_candidates):
        lexical_rank_score = (lexical_count - rank) / lexical_count
        scores[row_index] = scores.get(row_index, 0.0) + (0.65 * lexical_rank_score)

    for row_index in exact_title_matches:
        scores[row_index] = scores.get(row_index, 0.0) + 1.5

    return scores
