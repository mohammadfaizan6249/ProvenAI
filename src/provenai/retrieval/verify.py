"""Verification helpers for Phase 2 retrieval artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from provenai.config.settings import load_settings
from provenai.retrieval.corpus import count_jsonl_rows, count_sqlite_rows


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def verify_phase2_outputs(index_dir: Path, variant: str, backend: str) -> dict[str, Any]:
    """Check that required Phase 2 outputs exist and are internally consistent."""
    import numpy as np

    prefix = f"hotpotqa_{variant}_{backend}"
    required = {
        "corpus": index_dir / f"{prefix}_corpus.jsonl",
        "sqlite": index_dir / f"{prefix}_corpus.sqlite",
        "embeddings": index_dir / f"{prefix}_embeddings.npy",
        "faiss": index_dir / f"{prefix}.faiss",
        "diagnostics": index_dir / f"{prefix}_diagnostics.json",
        "metadata": index_dir / f"{prefix}_metadata.json",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Phase 2 outputs: {missing}")

    corpus_row_count = count_jsonl_rows(required["corpus"])
    sqlite_row_count = count_sqlite_rows(required["sqlite"])
    matrix = np.load(required["embeddings"], mmap_mode="r")
    diagnostics = load_json(required["diagnostics"])
    metadata = load_json(required["metadata"])

    if corpus_row_count != int(matrix.shape[0]):
        raise ValueError("Embedding row count does not match corpus row count.")
    if sqlite_row_count != corpus_row_count:
        raise ValueError("SQLite corpus projection row count does not match corpus JSONL row count.")
    if metadata["corpus_stats"]["canonical_rows"] != corpus_row_count:
        raise ValueError("Metadata canonical row count does not match corpus file.")
    if diagnostics["top_k"] <= 0:
        raise ValueError("Diagnostics top_k must be positive.")
    diagnostics_status = diagnostics.get("status", "complete")
    mean_recall = diagnostics["metrics"].get("mean_supporting_fact_title_recall")
    if diagnostics_status == "complete" and mean_recall is None:
        raise ValueError("Diagnostics completed without mean_supporting_fact_title_recall.")

    return {
        "corpus_rows": corpus_row_count,
        "vector_dim": int(matrix.shape[1]),
        "diagnostics_path": str(required["diagnostics"]),
        "diagnostics_status": diagnostics_status,
        "mean_supporting_fact_title_recall": mean_recall,
        "sqlite_path": str(required["sqlite"]),
    }


def main() -> None:
    """Run Phase 2 verification and print a compact summary."""
    settings = load_settings()
    summary = verify_phase2_outputs(
        index_dir=Path(settings["paths"]["index_dir"]),
        variant=settings["project"]["dataset_variant"],
        backend=settings["retrieval"]["embedding_backend"],
    )
    print("Phase 2 verification passed")
    print(f"  - corpus rows: {summary['corpus_rows']}")
    print(f"  - vector dim: {summary['vector_dim']}")
    print(f"  - sqlite projection: {summary['sqlite_path']}")
    print(f"  - diagnostics status: {summary['diagnostics_status']}")
    if summary["mean_supporting_fact_title_recall"] is None:
        print("  - mean supporting-fact title recall: skipped")
    else:
        print(
            "  - mean supporting-fact title recall:",
            f"{summary['mean_supporting_fact_title_recall']:.4f}",
        )
    print(f"  - diagnostics: {summary['diagnostics_path']}")
