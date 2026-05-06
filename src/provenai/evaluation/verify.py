"""Verification helpers for Phase 6 evaluation outputs."""

from __future__ import annotations

from pathlib import Path

from provenai.attribution.citation_audit import load_json
from provenai.config.settings import load_settings


def verify_phase6_outputs(report_path: Path) -> dict[str, object]:
    """Validate the latest Phase 6 evaluation report."""
    if not report_path.exists():
        raise FileNotFoundError(f"Missing Phase 6 evaluation report: {report_path}")

    report = load_json(report_path)
    aggregate = report.get("aggregate", {})
    required = {
        "examples",
        "answer_accuracy",
        "mean_fidelity_score",
        "mean_exact_f1",
        "mean_semantic_f1",
        "mean_influence_proxy_score",
        "verdict_counts",
    }
    if not required.issubset(aggregate):
        raise ValueError("Phase 6 aggregate metrics are incomplete.")
    if len(report.get("examples", [])) != aggregate["examples"]:
        raise ValueError("Phase 6 example count does not match aggregate summary.")

    return {
        "examples": aggregate["examples"],
        "answer_accuracy": aggregate["answer_accuracy"],
        "mean_fidelity_score": aggregate["mean_fidelity_score"],
        "mean_semantic_f1": aggregate["mean_semantic_f1"],
        "report_path": str(report_path),
    }


def main() -> None:
    """Run Phase 6 verification and print a compact summary."""
    settings = load_settings()
    report_path = Path(settings["paths"]["reports_dir"]) / "phase6" / "latest_evaluation.json"
    summary = verify_phase6_outputs(report_path)
    print("Phase 6 verification passed")
    print(f"  - examples: {summary['examples']}")
    print(f"  - answer_accuracy: {summary['answer_accuracy']:.4f}")
    print(f"  - mean_fidelity_score: {summary['mean_fidelity_score']:.4f}")
    print(f"  - mean_semantic_f1: {summary['mean_semantic_f1']:.4f}")
    print(f"  - report: {summary['report_path']}")
