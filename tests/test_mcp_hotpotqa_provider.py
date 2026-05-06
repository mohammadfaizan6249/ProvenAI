import json
import sqlite3
from pathlib import Path

from provenai.mcp.provider import HotpotQAMCPProvider
from provenai.mcp.repository import HotpotQARepository


def write_settings(tmp_path: Path, processed_dir: Path, index_dir: Path) -> Path:
    settings_path = tmp_path / "project.yaml"
    settings_path.write_text(
        "\n".join(
            [
                "project:",
                "  name: ProvenAI",
                "  task: explainable_multi_hop_qa",
                "  dataset_variant: distractor",
                "mcp:",
                "  server_name: ProvenAI MCP",
                "  transport: stdio",
                "  trace_enabled: true",
                f"  trace_dir: {tmp_path / 'reports' / 'mcp_traces'}",
                "paths:",
                f"  processed_data_dir: {processed_dir}",
                f"  index_dir: {index_dir}",
                f"  reports_dir: {tmp_path / 'reports'}",
                "retrieval:",
                "  top_k: 5",
                "  embedding_backend: sentence_transformers",
                "  hashing_features: 1024",
                "  batch_size: 32",
                "models:",
                "  embedding_model_name: sentence-transformers/all-MiniLM-L6-v2",
            ]
        ),
        encoding="utf-8",
    )
    return settings_path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def write_sqlite_projection(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            CREATE TABLE corpus_documents (
                row_index INTEGER PRIMARY KEY,
                corpus_id TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                sentence_count INTEGER NOT NULL,
                supporting_fact_hits INTEGER NOT NULL,
                source_splits TEXT NOT NULL,
                source_example_ids TEXT NOT NULL,
                source_doc_ids TEXT NOT NULL
            )
            """
        )
        cursor.execute(
            """
            INSERT INTO corpus_documents (
                row_index, corpus_id, title, text, sentence_count, supporting_fact_hits,
                source_splits, source_example_ids, source_doc_ids
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                0,
                "corpus_1",
                "Scott Derrickson",
                "Scott Derrickson is an American director.",
                1,
                1,
                json.dumps(["validation"]),
                json.dumps(["example_1"]),
                json.dumps(["example_1_doc_0"]),
            ),
        )
        connection.commit()


def build_test_files(tmp_path: Path) -> Path:
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "index"
    example = {
        "example_id": "example_1",
        "question": "Were Scott Derrickson and Ed Wood of the same nationality?",
        "answer": "yes",
        "supporting_facts": [{"title": "Scott Derrickson", "sent_id": 0}],
        "supporting_fact_titles": ["Scott Derrickson"],
        "evidence_documents": [
            {
                "title": "Scott Derrickson",
                "text": "Scott Derrickson is an American director.",
                "sentence_count": 1,
            }
        ],
    }
    write_jsonl(processed_dir / "hotpotqa_distractor_validation_examples.jsonl", [example])
    write_jsonl(
        index_dir / "hotpotqa_distractor_sentence_transformers_corpus.jsonl",
        [
            {
                "corpus_id": "corpus_1",
                "title": "Scott Derrickson",
                "text": "Scott Derrickson is an American director.",
                "sentence_count": 1,
                "supporting_fact_hits": 1,
                "source_splits": ["validation"],
                "source_example_ids": ["example_1"],
                "source_doc_ids": ["example_1_doc_0"],
            }
        ],
    )
    write_sqlite_projection(index_dir / "hotpotqa_distractor_sentence_transformers_corpus.sqlite")
    return write_settings(tmp_path, processed_dir, index_dir)


def test_repository_loads_example_and_supporting_facts(tmp_path: Path) -> None:
    settings_path = build_test_files(tmp_path)
    repository = HotpotQARepository(settings_path)

    example = repository.get_example("example_1")
    supporting = repository.get_supporting_facts("example_1")

    assert example["question"].startswith("Were Scott Derrickson")
    assert example["resource_uri"] == "hotpotqa://example/example_1"
    assert example["trace_tag"].startswith("PVR-")
    assert supporting["supporting_fact_titles"] == ["Scott Derrickson"]
    assert supporting["resource_uri"] == "hotpotqa://supporting-facts/example_1"
    assert any(item["relation"] == "supported_by_evidence" for item in supporting["related_resources"])


def test_repository_loads_embedded_example_evidence(tmp_path: Path) -> None:
    settings_path = build_test_files(tmp_path)
    repository = HotpotQARepository(settings_path)

    evidence = repository.get_example_evidence_document("example_1", 0)

    assert evidence["resource_uri"] == "hotpotqa://example-evidence/example_1/0"
    assert evidence["title"] == "Scott Derrickson"
    assert evidence["related_resources"][0]["relation"] == "contained_in_example"


def test_repository_loads_evidence_document_from_sqlite(tmp_path: Path) -> None:
    settings_path = build_test_files(tmp_path)
    repository = HotpotQARepository(settings_path)

    evidence = repository.get_evidence_document("corpus_1")

    assert evidence["title"] == "Scott Derrickson"
    assert evidence["source_example_ids"] == ["example_1"]
    assert evidence["resource_uri"] == "hotpotqa://evidence/sentence_transformers/corpus_1"
    assert evidence["related_resources"][0]["relation"] == "retrieved_from_example"


def test_provider_delegates_to_repository(tmp_path: Path) -> None:
    settings_path = build_test_files(tmp_path)
    provider = HotpotQAMCPProvider(settings_path)

    example = provider.get_example("example_1")
    embedded = provider.get_example_evidence_document("example_1", 0)
    evidence = provider.get_evidence_document("corpus_1")

    assert example["example_id"] == "example_1"
    assert embedded["doc_index"] == 0
    assert evidence["corpus_id"] == "corpus_1"
