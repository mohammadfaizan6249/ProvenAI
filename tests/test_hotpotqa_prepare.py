from pathlib import Path

from provenai.data.hotpotqa import (
    build_dev_subset,
    build_manifest,
    discover_hotpotqa_artifacts,
    flatten_evidence_records,
    normalize_example,
)


def test_discover_hotpotqa_artifacts_prefers_matching_variant() -> None:
    artifacts = discover_hotpotqa_artifacts(
        raw_dir=Path("data/raw/fullwiki-2"),
        variant="distractor",
    )
    assert artifacts.variant == "distractor"
    assert artifacts.metadata_path.name == "dataset_info.json"
    assert "validation" in artifacts.split_files


def test_normalize_example_shapes_supporting_facts_and_documents() -> None:
    record = {
        "id": "abc",
        "question": "Who wrote the book?",
        "answer": "Jane Doe",
        "type": "bridge",
        "level": "medium",
        "supporting_facts": {
            "title": ["Book Page", "Author Page"],
            "sent_id": [1, 0],
        },
        "context": {
            "title": ["Book Page", "Author Page"],
            "sentences": [
                ["Sentence one.", "Sentence two."],
                ["Author sentence."],
            ],
        },
    }

    normalized = normalize_example(record, split="validation", variant="distractor")

    assert normalized["example_id"] == "abc"
    assert normalized["document_count"] == 2
    assert normalized["supporting_fact_titles"] == ["Author Page", "Book Page"]
    assert normalized["evidence_documents"][0]["text"] == "Sentence one. Sentence two."


def test_flatten_evidence_records_marks_supporting_titles() -> None:
    example = {
        "example_id": "abc",
        "split": "validation",
        "dataset_variant": "distractor",
        "supporting_fact_titles": ["Author Page"],
        "evidence_documents": [
            {"title": "Book Page", "text": "Book text", "sentence_count": 2},
            {"title": "Author Page", "text": "Author text", "sentence_count": 1},
        ],
    }

    rows = flatten_evidence_records(example)

    assert len(rows) == 2
    assert rows[0]["is_supporting_fact_title"] is False
    assert rows[1]["is_supporting_fact_title"] is True


def test_build_dev_subset_is_deterministic() -> None:
    examples = [{"example_id": str(i)} for i in range(10)]
    first = build_dev_subset(examples, subset_size=4, seed=7)
    second = build_dev_subset(examples, subset_size=4, seed=7)
    assert first == second
    assert len(first) == 4


def test_build_manifest_summarizes_prepared_splits() -> None:
    artifacts = discover_hotpotqa_artifacts(Path("data/raw/fullwiki-2"), "distractor")
    prepared = {
        "validation": [
            {
                "document_count": 3,
                "example_id": "abc",
            },
            {
                "document_count": 2,
                "example_id": "def",
            },
        ]
    }
    config = {
        "project": {"name": "ProvenAI"},
        "data": {"random_seed": 42},
    }

    manifest = build_manifest(
        artifacts=artifacts,
        prepared_splits=prepared,
        dev_small=prepared["validation"][:1],
        config=config,
    )

    assert manifest["dataset_variant"] == "distractor"
    assert manifest["prepared_splits"]["validation"]["examples"] == 2
    assert manifest["total_evidence_documents"] == 5
