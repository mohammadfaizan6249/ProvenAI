"""Helpers for loading report artifacts into the UI apps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_optional_json(path: Path) -> dict[str, Any] | None:
    """Load a JSON file if it exists."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_latest_reports(reports_dir: Path) -> dict[str, dict[str, Any] | None]:
    """Load the latest report for each implemented phase."""
    return {
        "phase3": load_optional_json(reports_dir / "phase3" / "latest_report.json"),
        "phase4": load_optional_json(reports_dir / "phase4" / "latest_audit.json"),
        "phase5": load_optional_json(reports_dir / "phase5" / "latest_ablation.json"),
        "phase6": load_optional_json(reports_dir / "phase6" / "latest_evaluation.json"),
    }


def available_phase_labels(reports: dict[str, dict[str, Any] | None]) -> list[str]:
    """Return a list of human-readable available report labels."""
    labels = []
    for phase, payload in reports.items():
        if payload is not None:
            labels.append(phase.upper())
    return labels

