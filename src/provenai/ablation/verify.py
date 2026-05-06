"""Verification helpers for Phase 5 ablation outputs."""

from __future__ import annotations

from pathlib import Path

from provenai.ablation.engine import load_json
from provenai.config.settings import load_settings


def verify_phase5_outputs(report_path: Path) -> dict[str, object]:
    """Validate the latest Phase 5 ablation report."""
    if not report_path.exists():
        raise FileNotFoundError(f"Missing Phase 5 report: {report_path}")

    report = load_json(report_path)
    rows = report.get("ablation_rows", [])
    if not rows:
        raise ValueError("Phase 5 report contains no ablation rows.")
    if report.get("scoring_method") != "influence_proxy":
        raise ValueError("Unexpected Phase 5 scoring method.")

    required_row_keys = {
        "tag",
        "title",
        "cited",
        "answer_changed",
        "influence_proxy_score",
        "verdict",
    }
    for row in rows:
        if not required_row_keys.issubset(row):
            raise ValueError("Ablation row is missing required keys.")

    return {
        "example_id": report["example_id"],
        "documents_tested": report["summary"]["documents_tested"],
        "threshold_score": report["threshold_score"],
        "verdict_counts": report["summary"]["verdict_counts"],
        "report_path": str(report_path),
    }


def main() -> None:
    """Run Phase 5 verification and print a compact summary."""
    settings = load_settings()
    report_path = Path(settings["paths"]["reports_dir"]) / "phase5" / "latest_ablation.json"
    summary = verify_phase5_outputs(report_path)
    print("Phase 5 verification passed")
    print(f"  - example_id: {summary['example_id']}")
    print(f"  - documents_tested: {summary['documents_tested']}")
    print(f"  - threshold_score: {summary['threshold_score']:.4f}")
    for verdict, count in summary["verdict_counts"].items():
        print(f"  - {verdict}: {count}")
    print(f"  - report: {summary['report_path']}")

