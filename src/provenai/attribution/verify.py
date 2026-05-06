"""Verification helpers for Phase 4 attribution audits."""

from __future__ import annotations

from pathlib import Path

from provenai.attribution.citation_audit import load_json
from provenai.config.settings import load_settings


def verify_phase4_outputs(audit_path: Path) -> dict[str, object]:
    """Validate that the Phase 4 audit artifact is well-formed."""
    if not audit_path.exists():
        raise FileNotFoundError(f"Missing Phase 4 audit report: {audit_path}")

    audit = load_json(audit_path)
    required_metric_keys = {
        "exact_precision",
        "exact_recall",
        "exact_f1",
        "semantic_precision",
        "semantic_recall",
        "semantic_f1",
        "unsupported_citation_rate",
    }
    metrics = audit.get("metrics", {})
    if not required_metric_keys.issubset(metrics):
        raise ValueError("Phase 4 audit metrics are incomplete.")
    if audit.get("verdict") not in {"faithful", "mixed", "over-cited", "under-cited"}:
        raise ValueError("Phase 4 verdict is invalid.")

    return {
        "example_id": audit["example_id"],
        "verdict": audit["verdict"],
        "semantic_f1": metrics["semantic_f1"],
        "unsupported_citation_tags": audit["unsupported_citation_tags"],
        "missed_supporting_titles": audit["missed_supporting_titles"],
        "audit_path": str(audit_path),
    }


def main() -> None:
    """Run Phase 4 verification and print a compact summary."""
    settings = load_settings()
    audit_path = Path(settings["paths"]["reports_dir"]) / "phase4" / "latest_audit.json"
    summary = verify_phase4_outputs(audit_path)
    print("Phase 4 verification passed")
    print(f"  - example_id: {summary['example_id']}")
    print(f"  - verdict: {summary['verdict']}")
    print(f"  - semantic_f1: {summary['semantic_f1']:.4f}")
    print(
        "  - unsupported citations:",
        ", ".join(summary["unsupported_citation_tags"]) if summary["unsupported_citation_tags"] else "none",
    )
    print(
        "  - missed supporting titles:",
        ", ".join(summary["missed_supporting_titles"]) if summary["missed_supporting_titles"] else "none",
    )
    print(f"  - report: {summary['audit_path']}")

