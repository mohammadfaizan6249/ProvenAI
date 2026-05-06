"""Context selection helpers for Phase 3."""

from __future__ import annotations

from typing import Any

from provenai.mcp.client import call_tool
from provenai.retrieval.search import search_index


def get_phase3_context(example: dict[str, Any], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the retrieved documents used for Phase 3 generation."""
    mode = settings["inference"].get("retrieval_mode", "index_search")
    if _use_mcp_phase3_context(settings):
        return _get_phase3_context_via_mcp(example, settings, mode)
    if example.get("split") == "open_query":
        return search_index(example["question"], settings)
    if mode == "index_search":
        return search_index(example["question"], settings)
    if mode == "example_context":
        if not example.get("evidence_documents"):
            return search_index(example["question"], settings)
        return _build_example_context_docs(
            example_id=example["example_id"],
            evidence_documents=example["evidence_documents"],
            supporting_titles=set(example["supporting_fact_titles"]),
            top_k=int(settings["retrieval"]["top_k"]),
        )
    raise ValueError(f"Unsupported Phase 3 retrieval_mode: {mode}")


def _use_mcp_phase3_context(settings: dict[str, Any]) -> bool:
    """Return whether Phase 3 retrieval should flow through the MCP server."""
    return bool(settings.get("mcp", {}).get("use_for_phase3_context", False))


def _get_phase3_context_via_mcp(
    example: dict[str, Any],
    settings: dict[str, Any],
    mode: str,
) -> list[dict[str, Any]]:
    """Fetch Phase 3 retrieval context through the ProvenAI MCP server."""
    if example.get("split") == "open_query":
        return _search_hotpotqa_via_mcp(example["question"], settings)
    if mode == "index_search":
        return _search_hotpotqa_via_mcp(example["question"], settings)
    if mode == "example_context":
        example_id = example.get("example_id")
        if not example_id:
            return _search_hotpotqa_via_mcp(example["question"], settings)
        supporting_payload = _get_supporting_facts_via_mcp(example_id, settings)
        example_payload = _get_example_via_mcp(example_id, settings)
        evidence_documents = example_payload.get("evidence_documents", [])
        if not evidence_documents:
            return _search_hotpotqa_via_mcp(example["question"], settings)
        return _build_example_context_docs(
            example_id=example_id,
            evidence_documents=evidence_documents,
            supporting_titles=set(supporting_payload.get("supporting_fact_titles", [])),
            top_k=int(settings["retrieval"]["top_k"]),
            settings=settings,
        )
    raise ValueError(f"Unsupported Phase 3 retrieval_mode: {mode}")


def _search_hotpotqa_via_mcp(question: str, settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Run indexed retrieval through the ProvenAI MCP server."""
    payload = call_tool(
        "search_hotpotqa",
        {
            "question": question,
            "top_k": int(settings["retrieval"]["top_k"]),
            "backend": settings["retrieval"]["embedding_backend"],
        },
    )
    return payload["results"]


def _get_example_via_mcp(example_id: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Load one processed example through the ProvenAI MCP server."""
    del settings
    return call_tool("get_example", {"example_id": example_id})


def _get_supporting_facts_via_mcp(example_id: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Load example supporting facts through the ProvenAI MCP server."""
    del settings
    return call_tool("get_supporting_facts", {"example_id": example_id})


def _get_example_evidence_document_via_mcp(
    example_id: str,
    doc_index: int,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Load one embedded example evidence document through the MCP server."""
    del settings
    return call_tool(
        "get_example_evidence_document",
        {
            "example_id": example_id,
            "doc_index": int(doc_index),
        },
    )


def _build_example_context_docs(
    example_id: str,
    evidence_documents: list[dict[str, Any]],
    supporting_titles: set[str],
    top_k: int,
    settings: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build Phase 3 context docs for example-context retrieval mode."""
    docs = []
    ordered_documents = sorted(
        enumerate(evidence_documents),
        key=lambda item: (item[1]["title"] not in supporting_titles, item[1]["title"]),
    )
    for rank, (doc_index, document) in enumerate(ordered_documents[:top_k]):
        if settings is not None and _use_mcp_phase3_context(settings):
            payload = _get_example_evidence_document_via_mcp(example_id, doc_index, settings)
            text = payload["text"]
            sentence_count = int(payload["sentence_count"])
            resource_fields = {
                key: value
                for key, value in payload.items()
                if key
                in {
                    "resource_metadata",
                    "resource_uuid",
                    "resource_uri",
                    "trace_tag",
                    "resource_kind",
                    "related_resources",
                }
            }
        else:
            text = document["text"]
            sentence_count = int(document["sentence_count"])
            resource_fields = {}
        docs.append(
            {
                "tag": f"R{rank}",
                "rank": rank,
                "score": 1.0 if document["title"] in supporting_titles else 0.5,
                "corpus_id": f"{example_id}_{doc_index}",
                "title": document["title"],
                "text": text,
                "sentence_count": sentence_count,
                "supporting_fact_hits": int(document["title"] in supporting_titles),
                "source_example_ids": [example_id],
                **resource_fields,
            }
        )
    return docs
