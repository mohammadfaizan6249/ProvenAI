"""Prompt building for citation-aware QA."""

from __future__ import annotations

from pathlib import Path


def build_prompt(
    question: str,
    retrieved_docs: list[dict],
    template_path: str,
    doc_char_limit: int = 900,
) -> str:
    """Render the configured citation-aware prompt template."""
    template = Path(template_path).read_text(encoding="utf-8")
    retrieved_context = "\n\n".join(
        f"[{doc['tag']}] Title: {doc['title']}\nContent: {doc['text'][:doc_char_limit]}"
        for doc in retrieved_docs
    )
    return template.format(question=question, retrieved_context=retrieved_context)
