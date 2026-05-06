import json
from pathlib import Path

from provenai.data.verify import verify_phase1_outputs


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_verify_phase1_outputs_accepts_matching_manifest(tmp_path: Path) -> None:
    variant = "distractor"
    manifest = {
        "dataset_variant": variant,
        "prepared_splits": {
            "train": {"examples": 2},
            "validation": {"examples": 1},
        },
        "dev_small_examples": 1,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    write_jsonl(tmp_path / f"hotpotqa_{variant}_train_examples.jsonl", [{"id": 1}, {"id": 2}])
    write_jsonl(tmp_path / f"hotpotqa_{variant}_train_evidence.jsonl", [{"id": 1}])
    write_jsonl(tmp_path / f"hotpotqa_{variant}_validation_examples.jsonl", [{"id": 1}])
    write_jsonl(tmp_path / f"hotpotqa_{variant}_validation_evidence.jsonl", [{"id": 1}])
    write_jsonl(tmp_path / f"hotpotqa_{variant}_dev_small.jsonl", [{"id": 1}])

    summary = verify_phase1_outputs(tmp_path, variant)

    assert summary["dataset_variant"] == variant
    assert summary["files"][f"hotpotqa_{variant}_train_examples.jsonl"]["rows"] == 2
