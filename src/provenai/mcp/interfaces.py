"""Provider interfaces for ProvenAI MCP surfaces."""

from __future__ import annotations

from typing import Any, Protocol


class DatasetProvider(Protocol):
    """Common interface for dataset-backed MCP providers."""

    def get_example(self, example_id: str) -> dict[str, Any]:
        """Return one dataset example."""

    def get_supporting_facts(self, example_id: str) -> dict[str, Any]:
        """Return supporting-fact data for one example."""

    def get_example_evidence_document(self, example_id: str, doc_index: int) -> dict[str, Any]:
        """Return one evidence document embedded in a dataset example."""

    def get_evidence_document(self, corpus_id: str, backend: str | None = None) -> dict[str, Any]:
        """Return one retrieval/evidence document."""

    def search(
        self,
        question: str,
        top_k: int | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval over the provider's corpus."""
