"""Dataset preparation entrypoint."""

from __future__ import annotations

from pathlib import Path

from provenai.config.settings import load_settings
from provenai.data.hotpotqa import (
    build_dev_subset,
    build_manifest,
    dataclass_to_dict,
    discover_hotpotqa_artifacts,
    flatten_evidence_records,
    load_arrow_records,
    normalize_example,
    write_jsonl,
    write_manifest,
)


def main() -> None:
    """Normalize the configured HotpotQA variant into stable local files."""
    settings = load_settings()
    raw_dir = Path(settings["paths"]["raw_data_dir"])
    processed_dir = Path(settings["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    variant = settings["project"]["dataset_variant"]
    artifacts = discover_hotpotqa_artifacts(raw_dir=raw_dir, variant=variant)

    prepared_splits: dict[str, list[dict]] = {}
    for split_name, paths in artifacts.split_files.items():
        if split_name == "train" and not settings["data"]["include_train_split"]:
            continue
        if split_name == "validation" and not settings["data"]["include_validation_split"]:
            continue
        if split_name == "test":
            continue

        raw_records = load_arrow_records(paths)
        prepared_splits[split_name] = [
            normalize_example(record, split=split_name, variant=variant)
            for record in raw_records
        ]

    for split_name, examples in prepared_splits.items():
        write_jsonl(
            processed_dir / f"hotpotqa_{variant}_{split_name}_examples.jsonl",
            examples,
        )

        evidence_rows = []
        for example in examples:
            evidence_rows.extend(flatten_evidence_records(example))
        write_jsonl(
            processed_dir / f"hotpotqa_{variant}_{split_name}_evidence.jsonl",
            evidence_rows,
        )

    validation_examples = prepared_splits.get("validation", [])
    dev_small = build_dev_subset(
        validation_examples,
        subset_size=settings["data"]["dev_subset_size"],
        seed=settings["data"]["random_seed"],
    )
    write_jsonl(processed_dir / f"hotpotqa_{variant}_dev_small.jsonl", dev_small)

    manifest = build_manifest(
        artifacts=artifacts,
        prepared_splits=prepared_splits,
        dev_small=dev_small,
        config=settings,
    )
    manifest["source_artifacts"] = dataclass_to_dict(artifacts)
    write_manifest(processed_dir / "manifest.json", manifest)

    print(f"Prepared HotpotQA variant '{variant}' into {processed_dir}")
    for split_name, examples in prepared_splits.items():
        print(f"  - {split_name}: {len(examples)} examples")
    print(f"  - dev_small: {len(dev_small)} examples")
    print(f"  - manifest: {processed_dir / 'manifest.json'}")
