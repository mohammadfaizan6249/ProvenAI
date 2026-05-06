"""Phase 3 experiment runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from provenai.config.settings import load_settings
from provenai.evaluation.runner import build_open_query_report, build_phase3_report
from provenai.retrieval.corpus import load_jsonl, write_json


def main() -> None:
    """Run the Phase 3 QA pipeline for one configured example or free-text query."""
    parser = argparse.ArgumentParser(description="Run ProvenAI on a dataset example or open question.")
    parser.add_argument(
        "--question",
        type=str,
        help="Optional free-text question to run against the FAISS index.",
    )
    args = parser.parse_args()

    settings = load_settings()
    variant = settings["project"]["dataset_variant"]
    processed_dir = Path(settings["paths"]["processed_data_dir"])

    if args.question:
        report = build_open_query_report(args.question, settings)
    else:
        split = settings["inference"]["report_split"]
        examples = load_jsonl(processed_dir / f"hotpotqa_{variant}_{split}_examples.jsonl")
        example_index = int(settings["inference"]["demo_example_index"])
        example = examples[example_index]
        report = build_phase3_report(example, settings)

    if settings["inference"]["save_reports"]:
        reports_dir = Path(settings["paths"]["reports_dir"]) / "phase3"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"{report['example_id']}.json"
        latest_path = reports_dir / "latest_report.json"
        write_json(report_path, report)
        write_json(latest_path, report)
    else:
        report_path = None

    print("Phase 3 run complete")
    print(f"  - example_id: {report['example_id']}")
    print(f"  - mode: {report.get('query_mode', 'dataset_example')}")
    print(f"  - backend: {report['backend']}")
    print(f"  - question: {report['question']}")
    print(f"  - answer: {report['final_answer']}")
    print(f"  - citations: {', '.join(report['citations']) if report['citations'] else 'none'}")
    if report_path is not None:
        print(f"  - report: {report_path}")
