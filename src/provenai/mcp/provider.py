"""Dataset-backed MCP provider for processed HotpotQA assets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from provenai.mcp.interfaces import DatasetProvider
from provenai.mcp.repository import HotpotQARepository


class HotpotQAMCPProvider(DatasetProvider):
    """Expose processed HotpotQA data through a common adapter interface."""

    def __init__(self, settings_path: str | Path = "configs/project.yaml") -> None:
        self.repository = HotpotQARepository(settings_path)

    def get_example(self, example_id: str) -> dict[str, Any]:
        """Return one processed HotpotQA example."""
        return self.repository.get_example(example_id)

    def get_supporting_facts(self, example_id: str) -> dict[str, Any]:
        """Return supporting facts for one HotpotQA example."""
        return self.repository.get_supporting_facts(example_id)

    def get_example_evidence_document(self, example_id: str, doc_index: int) -> dict[str, Any]:
        """Return one evidence document embedded in a processed example."""
        return self.repository.get_example_evidence_document(example_id, doc_index)

    def get_evidence_document(self, corpus_id: str, backend: str | None = None) -> dict[str, Any]:
        """Return one indexed HotpotQA evidence document."""
        return self.repository.get_evidence_document(corpus_id, backend=backend)

    def search(
        self,
        question: str,
        top_k: int | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval over the indexed HotpotQA corpus."""
        return self.repository.search(question, top_k=top_k, backend=backend)
