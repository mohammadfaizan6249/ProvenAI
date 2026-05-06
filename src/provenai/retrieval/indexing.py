"""FAISS indexing and retrieval helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from provenai.retrieval.corpus import (
    build_corpus_stats,
    canonicalize_evidence_rows,
    load_jsonl,
    load_processed_evidence,
    load_processed_examples,
    write_corpus_sqlite_projection,
    write_json,
    write_jsonl,
)
from provenai.retrieval.diagnostics import compute_supporting_fact_title_recall
from provenai.retrieval.embeddings import build_embedder


def build_faiss_index(vectors: np.ndarray, metric: str) -> Any:
    """Build a FAISS index for the given embeddings."""
    import faiss

    if metric != "inner_product":
        raise ValueError(f"Unsupported FAISS metric: {metric}")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_faiss_index(index: Any, output_path: Path) -> None:
    """Persist a FAISS index to disk."""
    import faiss

    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))


def build_phase2_index_artifacts(
    settings: dict[str, Any],
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Build the canonical corpus, embeddings, diagnostics, and FAISS index."""
    variant = settings["project"]["dataset_variant"]
    processed_dir = Path(settings["paths"]["processed_data_dir"])
    index_dir = Path(settings["paths"]["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)
    _report_progress(progress_callback, "Loading processed evidence rows")

    source_rows = []
    for split in settings["retrieval"]["index_splits"]:
        source_rows.extend(load_processed_evidence(processed_dir, variant, split))

    _report_progress(progress_callback, "Canonicalizing retrieval corpus")
    canonical_rows = canonicalize_evidence_rows(source_rows)
    full_canonical_rows = len(canonical_rows)
    max_corpus_rows = int(settings["retrieval"].get("max_corpus_rows", 0) or 0)
    canonical_rows = _apply_corpus_limit(canonical_rows, max_corpus_rows)
    if max_corpus_rows > 0 and len(canonical_rows) < full_canonical_rows:
        _report_progress(
            progress_callback,
            (
                f"Applying index size limit: {len(canonical_rows)} of "
                f"{full_canonical_rows} canonical documents"
            ),
        )
    corpus_stats = build_corpus_stats(canonical_rows, source_rows)
    corpus_stats["full_canonical_rows"] = full_canonical_rows
    corpus_stats["index_limit_applied"] = max_corpus_rows if max_corpus_rows > 0 else full_canonical_rows

    _report_progress(
        progress_callback,
        (
            f"Encoding {len(canonical_rows)} corpus documents with "
            f"{settings['retrieval']['embedding_backend']}"
        ),
    )
    embedder = build_embedder(
        backend=settings["retrieval"]["embedding_backend"],
        hashing_features=settings["retrieval"]["hashing_features"],
        model_name=settings["models"].get("embedding_model_name"),
        batch_size=int(settings["retrieval"].get("batch_size", 32)),
        progress_callback=progress_callback,
        total_items=len(canonical_rows),
    )
    corpus_texts = (f"{row['title']}. {row['text']}" for row in canonical_rows)
    vectors = embedder.encode(corpus_texts).astype(np.float32)

    _report_progress(progress_callback, "Building FAISS index")
    index = build_faiss_index(vectors=vectors, metric=settings["retrieval"]["faiss_metric"])

    index_prefix = f"hotpotqa_{variant}_{settings['retrieval']['embedding_backend']}"
    corpus_path = index_dir / f"{index_prefix}_corpus.jsonl"
    sqlite_path = index_dir / f"{index_prefix}_corpus.sqlite"
    matrix_path = index_dir / f"{index_prefix}_embeddings.npy"
    faiss_path = index_dir / f"{index_prefix}.faiss"
    diagnostics_path = index_dir / f"{index_prefix}_diagnostics.json"
    metadata_path = index_dir / f"{index_prefix}_metadata.json"

    _report_progress(progress_callback, "Writing index artifacts to disk")
    write_jsonl(corpus_path, canonical_rows)
    write_corpus_sqlite_projection(sqlite_path, canonical_rows)
    np.save(matrix_path, vectors)
    save_faiss_index(index, faiss_path)

    metadata = {
        "dataset_variant": variant,
        "embedding_backend": settings["retrieval"]["embedding_backend"],
        "hashing_features": settings["retrieval"]["hashing_features"],
        "index_metric": settings["retrieval"]["faiss_metric"],
        "index_splits": settings["retrieval"]["index_splits"],
        "max_corpus_rows": max_corpus_rows,
        "corpus_stats": corpus_stats,
        "artifacts": {
            "corpus": str(corpus_path),
            "corpus_sqlite": str(sqlite_path),
            "embeddings": str(matrix_path),
            "faiss_index": str(faiss_path),
            "diagnostics": str(diagnostics_path),
        },
    }
    write_json(metadata_path, metadata)

    if not bool(settings["retrieval"].get("run_diagnostics", True)):
        diagnostics = {
            "status": "skipped",
            "reason": "Diagnostics were skipped for this build.",
            "evaluation_split": settings["retrieval"]["evaluation_split"],
            "evaluated_queries": 0,
            "top_k": settings["retrieval"]["top_k"],
            "metrics": {
                "mean_supporting_fact_title_recall": None,
                "hit_rate": None,
            },
            "sample_query": None,
        }
        write_json(diagnostics_path, diagnostics)
        _report_progress(progress_callback, "Index build complete (diagnostics skipped)")
        return {
            "corpus_rows": len(canonical_rows),
            "vector_dim": int(vectors.shape[1]) if len(vectors.shape) == 2 else 0,
            "faiss_path": str(faiss_path),
            "corpus_path": str(corpus_path),
            "sqlite_path": str(sqlite_path),
            "matrix_path": str(matrix_path),
            "diagnostics_path": str(diagnostics_path),
            "metadata_path": str(metadata_path),
            "retrieval_metrics": diagnostics["metrics"],
            "corpus_stats": corpus_stats,
            "diagnostics_status": diagnostics["status"],
            "full_corpus_rows": full_canonical_rows,
            "index_limit_applied": corpus_stats["index_limit_applied"],
        }

    _report_progress(progress_callback, "Running retrieval diagnostics")
    evaluation_split = settings["retrieval"]["evaluation_split"]
    eval_queries = load_processed_examples(processed_dir, variant, evaluation_split)
    dev_small_ids = {
        row["example_id"]
        for row in load_jsonl(processed_dir / f"hotpotqa_{variant}_dev_small.jsonl")
    }
    dev_queries = [row for row in eval_queries if row["example_id"] in dev_small_ids]
    if not dev_queries:
        dev_queries = eval_queries[: min(100, len(eval_queries))]

    query_vectors = embedder.encode([row["question"] for row in dev_queries]).astype(np.float32)
    scores, indices = index.search(query_vectors, settings["retrieval"]["top_k"])
    retrieved_titles = [
        [canonical_rows[int(idx)]["title"] for idx in row_indices if int(idx) >= 0]
        for row_indices in indices
    ]
    retrieval_metrics = compute_supporting_fact_title_recall(dev_queries, retrieved_titles)

    diagnostics = {
        "status": "complete",
        "evaluation_split": evaluation_split,
        "evaluated_queries": len(dev_queries),
        "top_k": settings["retrieval"]["top_k"],
        "metrics": retrieval_metrics,
        "sample_query": (
            {
                "example_id": dev_queries[0]["example_id"],
                "question": dev_queries[0]["question"],
                "supporting_fact_titles": dev_queries[0]["supporting_fact_titles"],
                "retrieved_titles": retrieved_titles[0],
                "scores": [float(score) for score in scores[0]],
            }
            if dev_queries
            else None
        ),
    }

    write_json(diagnostics_path, diagnostics)
    _report_progress(progress_callback, "Index build complete")

    return {
        "corpus_rows": len(canonical_rows),
        "vector_dim": int(vectors.shape[1]) if len(vectors.shape) == 2 else 0,
        "faiss_path": str(faiss_path),
        "corpus_path": str(corpus_path),
        "sqlite_path": str(sqlite_path),
        "matrix_path": str(matrix_path),
        "diagnostics_path": str(diagnostics_path),
        "metadata_path": str(metadata_path),
        "retrieval_metrics": retrieval_metrics,
        "corpus_stats": corpus_stats,
        "diagnostics_status": diagnostics["status"],
        "full_corpus_rows": full_canonical_rows,
        "index_limit_applied": corpus_stats["index_limit_applied"],
    }


def _report_progress(progress_callback: Any | None, message: str) -> None:
    """Emit a progress message when a callback is available."""
    if progress_callback is not None:
        progress_callback(message)


def _apply_corpus_limit(
    canonical_rows: list[dict[str, Any]],
    max_corpus_rows: int,
) -> list[dict[str, Any]]:
    """Optionally cap the canonical corpus size for lighter-weight index builds."""
    if max_corpus_rows <= 0 or max_corpus_rows >= len(canonical_rows):
        return canonical_rows
    return canonical_rows[:max_corpus_rows]
