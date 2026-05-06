"""FAISS index builder entrypoint."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

from provenai.config.settings import apply_runtime_overrides, load_settings
from provenai.retrieval.indexing import build_phase2_index_artifacts
from provenai.retrieval.corpus import count_jsonl_rows, iter_jsonl, write_corpus_sqlite_projection


def build_phase2_index(
    settings: dict[str, Any],
    runtime_overrides: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Build the Phase 2 index with optional runtime overrides and progress updates."""
    run_settings = apply_runtime_overrides(settings, runtime_overrides)
    index_dir = Path(run_settings["paths"]["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)
    return build_phase2_index_artifacts(run_settings, progress_callback=progress_callback)


def finalize_phase2_index_artifacts(
    settings: dict[str, Any],
    runtime_overrides: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    """Write missing metadata/diagnostics for an already-built Phase 2 index."""
    import numpy as np

    run_settings = apply_runtime_overrides(settings, runtime_overrides)
    variant = run_settings["project"]["dataset_variant"]
    backend = run_settings["retrieval"]["embedding_backend"]
    index_dir = Path(run_settings["paths"]["index_dir"])
    prefix = f"hotpotqa_{variant}_{backend}"

    corpus_path = index_dir / f"{prefix}_corpus.jsonl"
    sqlite_path = index_dir / f"{prefix}_corpus.sqlite"
    matrix_path = index_dir / f"{prefix}_embeddings.npy"
    faiss_path = index_dir / f"{prefix}.faiss"
    diagnostics_path = index_dir / f"{prefix}_diagnostics.json"
    metadata_path = index_dir / f"{prefix}_metadata.json"

    missing_core = [
        str(path.name)
        for path in (corpus_path, matrix_path, faiss_path)
        if not path.exists()
    ]
    if missing_core:
        raise FileNotFoundError(
            "Cannot finalize Phase 2 artifacts because core files are missing: "
            + ", ".join(missing_core)
        )

    if progress_callback is not None:
        progress_callback("Finalizing existing index artifacts")
        progress_callback("Loading corpus and embedding matrix metadata")

    corpus_rows = count_jsonl_rows(corpus_path)
    if progress_callback is not None:
        progress_callback("Writing SQLite corpus projection")
    write_corpus_sqlite_projection(sqlite_path, iter_jsonl(corpus_path))
    matrix = np.load(matrix_path, mmap_mode="r")

    metadata = {
        "dataset_variant": variant,
        "embedding_backend": backend,
        "hashing_features": run_settings["retrieval"]["hashing_features"],
        "index_metric": run_settings["retrieval"]["faiss_metric"],
        "index_splits": run_settings["retrieval"]["index_splits"],
        "corpus_stats": {
            "canonical_rows": int(corpus_rows),
        },
        "artifacts": {
            "corpus": str(corpus_path),
            "corpus_sqlite": str(sqlite_path),
            "embeddings": str(matrix_path),
            "faiss_index": str(faiss_path),
            "diagnostics": str(diagnostics_path),
        },
    }
    diagnostics = {
        "status": "skipped",
        "reason": "Finalized from existing artifacts without rerunning diagnostics.",
        "evaluation_split": run_settings["retrieval"]["evaluation_split"],
        "evaluated_queries": 0,
        "top_k": run_settings["retrieval"]["top_k"],
        "metrics": {
            "mean_supporting_fact_title_recall": None,
            "hit_rate": None,
        },
        "sample_query": None,
    }

    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=True), encoding="utf-8")

    if progress_callback is not None:
        progress_callback("Wrote missing metadata and diagnostics")
        progress_callback("Artifact finalization complete")

    return {
        "corpus_rows": corpus_rows,
        "vector_dim": int(matrix.shape[1]) if len(matrix.shape) == 2 else 0,
        "faiss_path": str(faiss_path),
        "corpus_path": str(corpus_path),
        "sqlite_path": str(sqlite_path),
        "matrix_path": str(matrix_path),
        "diagnostics_path": str(diagnostics_path),
        "metadata_path": str(metadata_path),
        "retrieval_metrics": diagnostics["metrics"],
        "diagnostics_status": diagnostics["status"],
    }


def main() -> None:
    """Build the canonical evidence corpus and persist a FAISS index."""
    parser = argparse.ArgumentParser(description="Build the ProvenAI FAISS index.")
    parser.add_argument(
        "--embedding-backend",
        type=str,
        help="Override retrieval.embedding_backend for this build.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Override retrieval.batch_size for this build.",
    )
    parser.add_argument(
        "--index-splits",
        nargs="+",
        help="Override retrieval.index_splits, e.g. --index-splits validation",
    )
    parser.add_argument(
        "--index-size",
        type=int,
        help="Override retrieval.max_corpus_rows for this build.",
    )
    parser.add_argument(
        "--skip-diagnostics",
        action="store_true",
        help="Skip the post-build retrieval diagnostics pass.",
    )
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Write missing metadata/diagnostics from existing corpus, embeddings, and FAISS files.",
    )
    args = parser.parse_args()

    settings = load_settings()
    runtime_overrides: dict[str, Any] = {}
    retrieval_overrides: dict[str, Any] = {}
    if args.embedding_backend:
        retrieval_overrides["embedding_backend"] = args.embedding_backend
    if args.batch_size:
        retrieval_overrides["batch_size"] = args.batch_size
    if args.index_splits:
        retrieval_overrides["index_splits"] = args.index_splits
    if args.index_size is not None:
        retrieval_overrides["max_corpus_rows"] = args.index_size
    if args.skip_diagnostics:
        retrieval_overrides["run_diagnostics"] = False
    if retrieval_overrides:
        runtime_overrides["retrieval"] = retrieval_overrides

    def log_progress(message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        print(f"[{timestamp}] {message}", flush=True)

    active_retrieval = {**settings["retrieval"], **retrieval_overrides}
    log_progress(
        "Starting index build "
        f"(backend={active_retrieval['embedding_backend']}, "
        f"batch_size={active_retrieval.get('batch_size')}, "
        f"index_splits={active_retrieval.get('index_splits')}, "
        f"index_size={active_retrieval.get('max_corpus_rows') or 'full'})"
    )
    if args.finalize_existing:
        artifacts = finalize_phase2_index_artifacts(
            settings,
            runtime_overrides=runtime_overrides or None,
            progress_callback=log_progress,
        )
    else:
        artifacts = build_phase2_index(
            settings,
            runtime_overrides=runtime_overrides or None,
            progress_callback=log_progress,
        )
    print("Phase 2 index build complete")
    print(f"  - corpus rows: {artifacts['corpus_rows']}")
    print(f"  - full corpus rows: {artifacts.get('full_corpus_rows', artifacts['corpus_rows'])}")
    print(f"  - index size target: {artifacts.get('index_limit_applied', artifacts['corpus_rows'])}")
    print(f"  - vector dim: {artifacts['vector_dim']}")
    print(f"  - faiss index: {artifacts['faiss_path']}")
    print(f"  - sqlite projection: {artifacts['sqlite_path']}")
    mean_recall = artifacts["retrieval_metrics"]["mean_supporting_fact_title_recall"]
    print(f"  - diagnostics status: {artifacts.get('diagnostics_status', 'complete')}")
    if mean_recall is None:
        print("  - mean supporting-fact title recall: skipped")
    else:
        print(
            "  - mean supporting-fact title recall:",
            f"{mean_recall:.4f}",
        )
    print(f"  - diagnostics: {artifacts['diagnostics_path']}")
