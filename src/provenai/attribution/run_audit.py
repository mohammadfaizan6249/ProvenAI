"""Phase 4 attribution audit runner."""

from __future__ import annotations

from pathlib import Path

from provenai.attribution.citation_audit import audit_report, load_json, write_json
from provenai.config.settings import load_settings


def main() -> None:
    """Run the Phase 4 audit against the latest Phase 3 report."""
    settings = load_settings()
    reports_dir = Path(settings["paths"]["reports_dir"])
    phase3_report_path = reports_dir / "phase3" / "latest_report.json"
    phase4_dir = reports_dir / "phase4"
    phase4_dir.mkdir(parents=True, exist_ok=True)

    report = load_json(phase3_report_path)
    semantic_threshold = float(settings["evaluation"]["semantic_similarity_threshold"])
    audit = audit_report(
        report,
        semantic_threshold=semantic_threshold,
        use_semantic_attribution=bool(settings["evaluation"].get("use_semantic_attribution", True)),
    )

    report_path = phase4_dir / f"{audit['example_id']}.json"
    latest_path = phase4_dir / "latest_audit.json"
    write_json(report_path, audit)
    write_json(latest_path, audit)

    print("Phase 4 audit complete")
    print(f"  - example_id: {audit['example_id']}")
    print(f"  - verdict: {audit['verdict']}")
    print(
        f"  - fidelity_score ({audit['fidelity_scoring_mode']}): "
        f"{audit['fidelity_score_percent']:.2f}%"
    )
    print(f"  - exact_f1: {audit['metrics']['exact_f1']:.4f}")
    print(f"  - semantic_f1: {audit['metrics']['semantic_f1']:.4f}")
    print(
        "  - unsupported citations:",
        ", ".join(audit["unsupported_citation_tags"]) if audit["unsupported_citation_tags"] else "none",
    )
    print(
        "  - missed supporting titles:",
        ", ".join(audit["missed_supporting_titles"]) if audit["missed_supporting_titles"] else "none",
    )
    print(f"  - report: {latest_path}")
