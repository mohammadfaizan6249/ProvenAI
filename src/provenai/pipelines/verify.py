"""Verification helpers for Phase 3 answer generation outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from provenai.attribution.citations import extract_citation_tags
from provenai.config.settings import load_settings


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def verify_phase3_outputs(reports_dir: Path) -> dict[str, Any]:
    """Validate the latest saved Phase 3 report."""
    latest_path = reports_dir / "latest_report.json"
    if not latest_path.exists():
        raise FileNotFoundError(f"Missing Phase 3 report: {latest_path}")

    report = load_json(latest_path)
    if not report.get("final_answer"):
        raise ValueError("Final answer is empty.")
    if not report.get("retrieved_docs"):
        raise ValueError("Retrieved docs are missing from the report.")

    parsed_citations = extract_citation_tags(report["final_answer"])
    if parsed_citations != report["citations"]:
        raise ValueError("Citation tags in the answer do not match the saved citation list.")
    if report.get("backend") == "transformers" and not report.get("model_name"):
        raise ValueError("Transformers report is missing the model name.")

    return {
        "example_id": report["example_id"],
        "backend": report["backend"],
        "citations": report["citations"],
        "retrieved_docs": len(report["retrieved_docs"]),
        "report_path": str(latest_path),
        "model_name": report.get("model_name"),
    }


def main() -> None:
    """Run Phase 3 verification and print a compact summary."""
    settings = load_settings()
    reports_dir = Path(settings["paths"]["reports_dir"]) / "phase3"
    summary = verify_phase3_outputs(reports_dir)
    print("Phase 3 verification passed")
    print(f"  - example_id: {summary['example_id']}")
    print(f"  - backend: {summary['backend']}")
    if summary.get("model_name"):
        print(f"  - model: {summary['model_name']}")
    print(f"  - citations: {', '.join(summary['citations']) if summary['citations'] else 'none'}")
    print(f"  - retrieved_docs: {summary['retrieved_docs']}")
    print(f"  - report: {summary['report_path']}")
