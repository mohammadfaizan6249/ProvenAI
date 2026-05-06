"""HotpotQA dataset discovery, normalization, and manifest helpers."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class HotpotSplitArtifacts:
    """Resolved dataset metadata and Arrow files for one split family."""

    variant: str
    metadata_path: Path
    root_dir: Path
    split_files: dict[str, list[Path]]
    num_examples: dict[str, int]


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def discover_hotpotqa_artifacts(raw_dir: Path, variant: str) -> HotpotSplitArtifacts:
    """Locate the requested HotpotQA variant inside the repository cache."""
    dataset_infos = sorted(raw_dir.rglob("dataset_info.json"))
    matches: list[tuple[Path, dict[str, Any]]] = []
    for metadata_path in dataset_infos:
        info = load_json(metadata_path)
        if info.get("dataset_name") == "hotpot_qa" and info.get("config_name") == variant:
            matches.append((metadata_path, info))

    if not matches:
        raise FileNotFoundError(
            f"Could not find HotpotQA metadata for variant '{variant}' under {raw_dir}."
        )

    metadata_path, info = _choose_variant_match(matches)
    root_dir = metadata_path.parent
    split_files = _collect_split_files(root_dir)
    num_examples = {
        split_name: split_info["num_examples"]
        for split_name, split_info in info.get("splits", {}).items()
    }
    return HotpotSplitArtifacts(
        variant=variant,
        metadata_path=metadata_path,
        root_dir=root_dir,
        split_files=split_files,
        num_examples=num_examples,
    )


def _choose_variant_match(
    matches: list[tuple[Path, dict[str, Any]]],
) -> tuple[Path, dict[str, Any]]:
    """Prefer the deeper nested Hugging Face cache path when multiple match."""
    matches.sort(key=lambda item: (len(item[0].parts), str(item[0])), reverse=True)
    return matches[0]


def _collect_split_files(root_dir: Path) -> dict[str, list[Path]]:
    """Gather Arrow files by split name."""
    split_files: dict[str, list[Path]] = {}
    for arrow_path in sorted(root_dir.glob("*.arrow")):
        split_name = _infer_split_name(arrow_path.name)
        split_files.setdefault(split_name, []).append(arrow_path)
    return split_files


def _infer_split_name(filename: str) -> str:
    """Map a HotpotQA Arrow filename to a split name."""
    if "-train-" in filename or filename.endswith("train.arrow"):
        return "train"
    if "-validation" in filename or filename.endswith("validation.arrow"):
        return "validation"
    if "-test" in filename or filename.endswith("test.arrow"):
        return "test"
    raise ValueError(f"Unable to infer split name from filename: {filename}")


def load_arrow_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Read one or more Arrow IPC files or streams into Python dictionaries."""
    try:
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read HotpotQA Arrow cache files. "
            "Install project dependencies before running Phase 1 preparation."
        ) from exc

    records: list[dict[str, Any]] = []
    for path in paths:
        try:
            with ipc.open_file(path) as reader:
                table = reader.read_all()
        except Exception:
            with path.open("rb") as handle:
                with ipc.open_stream(handle) as reader:
                    table = reader.read_all()
        for row in table.to_pylist():
            records.append(row)
    return records


def normalize_example(record: dict[str, Any], split: str, variant: str) -> dict[str, Any]:
    """Normalize one HotpotQA example to a stable project-owned schema."""
    supporting_titles = list(record["supporting_facts"]["title"])
    supporting_sentence_ids = list(record["supporting_facts"]["sent_id"])
    context_titles = list(record["context"]["title"])
    context_sentences = list(record["context"]["sentences"])

    evidence_documents = []
    for title, sentences in zip(context_titles, context_sentences):
        clean_sentences = [str(sentence).strip() for sentence in sentences]
        evidence_documents.append(
            {
                "title": title,
                "sentences": clean_sentences,
                "text": " ".join(sentence for sentence in clean_sentences if sentence),
                "sentence_count": len(clean_sentences),
            }
        )

    supporting_facts = []
    for title, sent_id in zip(supporting_titles, supporting_sentence_ids):
        supporting_facts.append({"title": title, "sent_id": int(sent_id)})

    return {
        "example_id": record["id"],
        "question": record["question"].strip(),
        "answer": record["answer"].strip(),
        "question_type": record["type"],
        "difficulty_level": record["level"],
        "dataset_variant": variant,
        "split": split,
        "supporting_facts": supporting_facts,
        "supporting_fact_titles": sorted({fact["title"] for fact in supporting_facts}),
        "evidence_documents": evidence_documents,
        "context_titles": context_titles,
        "document_count": len(evidence_documents),
    }


def flatten_evidence_records(example: dict[str, Any]) -> list[dict[str, Any]]:
    """Create retrieval-ready evidence rows from one normalized example."""
    records = []
    for doc_index, document in enumerate(example["evidence_documents"]):
        records.append(
            {
                "example_id": example["example_id"],
                "split": example["split"],
                "dataset_variant": example["dataset_variant"],
                "doc_id": f"{example['example_id']}_doc_{doc_index}",
                "doc_index": doc_index,
                "title": document["title"],
                "text": document["text"],
                "sentence_count": document["sentence_count"],
                "is_supporting_fact_title": document["title"]
                in set(example["supporting_fact_titles"]),
            }
        )
    return records


def build_dev_subset(
    examples: list[dict[str, Any]],
    subset_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Create a deterministic shuffled subset for quick iteration."""
    if subset_size <= 0:
        return []
    rng = random.Random(seed)
    ordered = list(examples)
    rng.shuffle(ordered)
    return ordered[: min(subset_size, len(ordered))]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Persist records as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """Persist the preparation manifest as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8")


def build_manifest(
    artifacts: HotpotSplitArtifacts,
    prepared_splits: dict[str, list[dict[str, Any]]],
    dev_small: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Build a preparation manifest for reproducibility."""
    split_summary = {}
    total_examples = 0
    total_evidence_records = 0
    for split_name, examples in prepared_splits.items():
        evidence_count = sum(example["document_count"] for example in examples)
        split_summary[split_name] = {
            "examples": len(examples),
            "expected_examples": artifacts.num_examples.get(split_name),
            "source_files": [str(path) for path in artifacts.split_files.get(split_name, [])],
            "evidence_documents": evidence_count,
        }
        total_examples += len(examples)
        total_evidence_records += evidence_count

    return {
        "project": config["project"]["name"],
        "dataset_variant": artifacts.variant,
        "raw_root_dir": str(artifacts.root_dir),
        "metadata_path": str(artifacts.metadata_path),
        "prepared_splits": split_summary,
        "dev_small_examples": len(dev_small),
        "total_examples": total_examples,
        "total_evidence_documents": total_evidence_records,
        "random_seed": config["data"]["random_seed"],
    }


def serialize_artifacts(artifacts: HotpotSplitArtifacts) -> dict[str, Any]:
    """Convert dataset discovery results into a manifest-friendly structure."""
    return {
        "variant": artifacts.variant,
        "metadata_path": str(artifacts.metadata_path),
        "root_dir": str(artifacts.root_dir),
        "split_files": {key: [str(path) for path in value] for key, value in artifacts.split_files.items()},
        "num_examples": artifacts.num_examples,
    }


def dataclass_to_dict(instance: HotpotSplitArtifacts) -> dict[str, Any]:
    """Convert dataclass content while stringifying `Path` values."""
    raw = asdict(instance)
    raw["metadata_path"] = str(instance.metadata_path)
    raw["root_dir"] = str(instance.root_dir)
    raw["split_files"] = {
        key: [str(path) for path in value] for key, value in instance.split_files.items()
    }
    return raw
