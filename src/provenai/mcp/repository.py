"""Repository access for processed HotpotQA MCP resources."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from provenai.config.settings import apply_runtime_overrides, load_settings
from provenai.mcp.identity import (
    attach_resource_metadata,
    build_example_evidence_resource_metadata,
    build_example_resource_metadata,
    build_index_evidence_resource_metadata,
    build_resource_reference,
    build_supporting_facts_resource_metadata,
)
from provenai.retrieval.corpus import iter_jsonl, load_json
from provenai.retrieval.search import search_index


class HotpotQARepository:
    """Load processed HotpotQA assets for MCP resources and tools."""

    def __init__(self, settings_path: str | Path = "configs/project.yaml") -> None:
        self.settings_path = str(settings_path)
        self.settings = load_settings(settings_path)
        self.variant = self.settings["project"]["dataset_variant"]
        self.processed_dir = Path(self.settings["paths"]["processed_data_dir"])
        self.index_dir = Path(self.settings["paths"]["index_dir"])

    def get_manifest(self) -> dict[str, Any]:
        """Return the processed dataset manifest."""
        manifest_path = self.processed_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Processed HotpotQA manifest is missing at {manifest_path}."
            )
        return load_json(manifest_path)

    def get_example(self, example_id: str) -> dict[str, Any]:
        """Load one processed example by id."""
        for path in self._example_paths():
            row = _find_first_jsonl_row(path, "example_id", example_id)
            if row is not None:
                metadata = build_example_resource_metadata(self.variant, example_id)
                related_resources = [
                    build_resource_reference(
                        build_supporting_facts_resource_metadata(self.variant, example_id),
                        relation="has_supporting_facts",
                    )
                ]
                for doc_index, document in enumerate(row.get("evidence_documents", [])):
                    related_resources.append(
                        build_resource_reference(
                            build_example_evidence_resource_metadata(self.variant, example_id, doc_index),
                            relation="contains_evidence",
                            title=document.get("title"),
                            extra={"doc_index": int(doc_index)},
                        )
                    )
                return attach_resource_metadata(
                    row,
                    metadata,
                    related_resources=related_resources,
                )
        raise KeyError(f"Could not find HotpotQA example_id '{example_id}'.")

    def get_supporting_facts(self, example_id: str) -> dict[str, Any]:
        """Return supporting facts for one example."""
        example = self.get_example(example_id)
        supporting_titles = set(example.get("supporting_fact_titles", []))
        related_resources = [
            build_resource_reference(
                build_example_resource_metadata(self.variant, example_id),
                relation="derived_from_example",
            )
        ]
        for doc_index, document in enumerate(example.get("evidence_documents", [])):
            if document.get("title") not in supporting_titles:
                continue
            related_resources.append(
                build_resource_reference(
                    build_example_evidence_resource_metadata(self.variant, example_id, doc_index),
                    relation="supported_by_evidence",
                    title=document.get("title"),
                    extra={"doc_index": int(doc_index)},
                )
            )
        payload = {
            "example_id": example["example_id"],
            "question": example["question"],
            "supporting_facts": example.get("supporting_facts", []),
            "supporting_fact_titles": example.get("supporting_fact_titles", []),
        }
        metadata = build_supporting_facts_resource_metadata(self.variant, example_id)
        return attach_resource_metadata(payload, metadata, related_resources=related_resources)

    def get_example_evidence_document(self, example_id: str, doc_index: int) -> dict[str, Any]:
        """Return one evidence document embedded in a processed example."""
        example = self.get_example(example_id)
        evidence_documents = example.get("evidence_documents", [])
        resolved_doc_index = int(doc_index)
        if resolved_doc_index < 0 or resolved_doc_index >= len(evidence_documents):
            raise IndexError(
                f"Evidence doc index {resolved_doc_index} is out of range for example '{example_id}'."
            )
        document = dict(evidence_documents[resolved_doc_index])
        payload = {
            "example_id": example_id,
            "doc_index": resolved_doc_index,
            "title": document["title"],
            "text": document["text"],
            "sentence_count": int(document["sentence_count"]),
        }
        metadata = build_example_evidence_resource_metadata(self.variant, example_id, resolved_doc_index)
        related_resources = [
            build_resource_reference(
                build_example_resource_metadata(self.variant, example_id),
                relation="contained_in_example",
            )
        ]
        return attach_resource_metadata(payload, metadata, related_resources=related_resources)

    def get_evidence_document(self, corpus_id: str, backend: str | None = None) -> dict[str, Any]:
        """Load one indexed evidence row by corpus id."""
        resolved_backend = backend or self.settings["retrieval"]["embedding_backend"]
        sqlite_path = self.index_dir / f"hotpotqa_{self.variant}_{resolved_backend}_corpus.sqlite"
        if sqlite_path.exists():
            row = _fetch_sqlite_document_by_corpus_id(sqlite_path, corpus_id)
            if row is not None:
                row["embedding_backend"] = resolved_backend
                return self._attach_index_evidence_identity(row, resolved_backend)

        corpus_path = self.index_dir / f"hotpotqa_{self.variant}_{resolved_backend}_corpus.jsonl"
        if corpus_path.exists():
            row = _find_first_jsonl_row(corpus_path, "corpus_id", corpus_id)
            if row is not None:
                row["embedding_backend"] = resolved_backend
                return self._attach_index_evidence_identity(row, resolved_backend)

        raise KeyError(
            f"Could not find corpus_id '{corpus_id}' for embedding backend '{resolved_backend}'."
        )

    def search(
        self,
        question: str,
        top_k: int | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval using the existing Phase 2 search pipeline."""
        if not question.strip():
            raise ValueError("Question must not be empty.")

        retrieval_overrides: dict[str, Any] = {}
        if top_k is not None:
            retrieval_overrides["top_k"] = int(top_k)
        if backend:
            retrieval_overrides["embedding_backend"] = backend

        runtime_overrides = {"retrieval": retrieval_overrides} if retrieval_overrides else None
        run_settings = apply_runtime_overrides(self.settings, runtime_overrides)
        results = search_index(question.strip(), run_settings)
        annotated_results = [
            self._attach_index_evidence_identity(result, run_settings["retrieval"]["embedding_backend"])
            for result in results
        ]
        return {
            "question": question.strip(),
            "dataset_variant": self.variant,
            "embedding_backend": run_settings["retrieval"]["embedding_backend"],
            "top_k": int(run_settings["retrieval"]["top_k"]),
            "results": annotated_results,
        }

    def _example_paths(self) -> Iterable[Path]:
        """Return the processed example files searched by the provider."""
        yield self.processed_dir / f"hotpotqa_{self.variant}_validation_examples.jsonl"
        yield self.processed_dir / f"hotpotqa_{self.variant}_train_examples.jsonl"
        yield self.processed_dir / f"hotpotqa_{self.variant}_dev_small.jsonl"

    def _attach_index_evidence_identity(self, row: dict[str, Any], backend: str) -> dict[str, Any]:
        """Attach stable identity metadata to one indexed evidence record."""
        corpus_id = str(row["corpus_id"])
        metadata = build_index_evidence_resource_metadata(self.variant, corpus_id, backend)
        related_resources = [
            build_resource_reference(
                build_example_resource_metadata(self.variant, example_id),
                relation="retrieved_from_example",
                extra={"example_id": example_id},
            )
            for example_id in row.get("source_example_ids", [])
        ]
        return attach_resource_metadata(row, metadata, related_resources=related_resources)


def _find_first_jsonl_row(path: Path, key: str, value: str) -> dict[str, Any] | None:
    """Scan a JSONL file and return the first matching row."""
    if not path.exists():
        return None
    for row in iter_jsonl(path):
        if row.get(key) == value:
            return row
    return None


def _fetch_sqlite_document_by_corpus_id(path: Path, corpus_id: str) -> dict[str, Any] | None:
    """Load one corpus row from the SQLite projection."""
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()
        fetched = cursor.execute(
            """
            SELECT
                corpus_id,
                title,
                text,
                sentence_count,
                supporting_fact_hits,
                source_splits,
                source_example_ids,
                source_doc_ids
            FROM corpus_documents
            WHERE corpus_id = ?
            LIMIT 1
            """,
            (corpus_id,),
        ).fetchone()
    if fetched is None:
        return None
    return {
        "corpus_id": fetched["corpus_id"],
        "title": fetched["title"],
        "text": fetched["text"],
        "sentence_count": int(fetched["sentence_count"]),
        "supporting_fact_hits": int(fetched["supporting_fact_hits"]),
        "source_splits": json.loads(fetched["source_splits"]),
        "source_example_ids": json.loads(fetched["source_example_ids"]),
        "source_doc_ids": json.loads(fetched["source_doc_ids"]),
    }
