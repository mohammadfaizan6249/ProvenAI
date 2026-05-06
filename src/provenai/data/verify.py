"""Phase 1 verification helpers for processed HotpotQA artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from provenai.config.settings import load_settings


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def count_jsonl_rows(path: Path) -> int:
    """Count non-empty JSONL lines."""
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def verify_phase1_outputs(processed_dir: Path, variant: str) -> dict[str, Any]:
    """Check that required Phase 1 outputs exist and are internally consistent."""
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")

    manifest = load_json(manifest_path)
    required_files = [
        processed_dir / f"hotpotqa_{variant}_train_examples.jsonl",
        processed_dir / f"hotpotqa_{variant}_train_evidence.jsonl",
        processed_dir / f"hotpotqa_{variant}_validation_examples.jsonl",
        processed_dir / f"hotpotqa_{variant}_validation_evidence.jsonl",
        processed_dir / f"hotpotqa_{variant}_dev_small.jsonl",
    ]

    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing required Phase 1 outputs: {missing_files}")

    summary = {
        "manifest_path": str(manifest_path),
        "dataset_variant": manifest["dataset_variant"],
        "files": {},
    }

    for path in required_files:
        summary["files"][path.name] = {"rows": count_jsonl_rows(path)}

    train_count = summary["files"][f"hotpotqa_{variant}_train_examples.jsonl"]["rows"]
    validation_count = summary["files"][f"hotpotqa_{variant}_validation_examples.jsonl"]["rows"]
    dev_small_count = summary["files"][f"hotpotqa_{variant}_dev_small.jsonl"]["rows"]

    if train_count != manifest["prepared_splits"]["train"]["examples"]:
        raise ValueError("Train example count does not match manifest.")
    if validation_count != manifest["prepared_splits"]["validation"]["examples"]:
        raise ValueError("Validation example count does not match manifest.")
    if dev_small_count != manifest["dev_small_examples"]:
        raise ValueError("dev_small count does not match manifest.")

    return summary


def main() -> None:
    """Run Phase 1 output verification and print a compact summary."""
    settings = load_settings()
    processed_dir = Path(settings["paths"]["processed_data_dir"])
    variant = settings["project"]["dataset_variant"]
    summary = verify_phase1_outputs(processed_dir=processed_dir, variant=variant)

    print("Phase 1 verification passed")
    print(f"  - variant: {summary['dataset_variant']}")
    print(f"  - manifest: {summary['manifest_path']}")
    for name, info in summary["files"].items():
        print(f"  - {name}: {info['rows']} rows")

