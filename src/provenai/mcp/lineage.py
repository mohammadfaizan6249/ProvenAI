"""TraceMap helpers for connecting answers back to MCP resources."""

from __future__ import annotations

from typing import Any

from provenai.attribution.citations import extract_citation_tags


def build_trace_map(
    *,
    question: str,
    final_answer: str,
    citations: list[str],
    retrieved_docs: list[dict[str, Any]],
    reasoning_chain: list[str] | None = None,
    evidence_summary: str = "",
) -> dict[str, Any]:
    """Build a lightweight answer-to-resource lineage graph for one QA run."""
    reasoning_chain = reasoning_chain or []
    docs_by_tag = {str(document["tag"]): document for document in retrieved_docs}
    reasoning_tags = _unique_tags_from_blocks([*reasoning_chain, evidence_summary])
    unresolved_citations = [tag for tag in citations if tag not in docs_by_tag]
    reasoning_only_tags = [tag for tag in reasoning_tags if tag not in citations]

    nodes: list[dict[str, Any]] = [
        {"id": "question", "type": "question", "label": question},
        {"id": "answer", "type": "answer", "label": final_answer},
    ]
    edges: list[dict[str, Any]] = [
        {"source": "question", "target": "answer", "relation": "answered_with"},
    ]

    answer_resource_lineage: list[dict[str, Any]] = []
    seen_resource_ids: set[str] = set()
    related_resources: dict[str, dict[str, Any]] = {}

    for document in retrieved_docs:
        resource_id = _resource_id(document)
        if resource_id not in seen_resource_ids:
            nodes.append(_resource_node(document, cited=str(document["tag"]) in citations))
            seen_resource_ids.add(resource_id)
        edges.append({"source": "question", "target": resource_id, "relation": "retrieved"})

        for related in document.get("related_resources", []):
            related_id = str(related.get("resource_uuid") or related.get("resource_uri") or "")
            if not related_id:
                continue
            if related_id not in related_resources:
                related_resources[related_id] = {
                    "id": related_id,
                    "type": "related_resource",
                    "label": str(related.get("title") or related.get("resource_uri")),
                    "resource_uuid": related.get("resource_uuid"),
                    "resource_uri": related.get("resource_uri"),
                    "trace_tag": related.get("trace_tag"),
                    "resource_kind": related.get("resource_kind"),
                }
            edges.append(
                {
                    "source": resource_id,
                    "target": related_id,
                    "relation": str(related.get("relation", "related_to")),
                }
            )

    for tag in citations:
        citation_id = f"citation:{tag}"
        nodes.append({"id": citation_id, "type": "citation", "label": tag})
        edges.append({"source": "answer", "target": citation_id, "relation": "uses_citation"})
        document = docs_by_tag.get(tag)
        if document is None:
            answer_resource_lineage.append(
                {
                    "tag": tag,
                    "resolved": False,
                    "resource_uuid": None,
                    "resource_uri": None,
                    "trace_tag": None,
                    "title": None,
                    "relation": "unresolved_citation",
                    "related_resources": [],
                }
            )
            continue

        resource_id = _resource_id(document)
        edges.append({"source": citation_id, "target": resource_id, "relation": "grounds_answer"})
        answer_resource_lineage.append(
            {
                "tag": tag,
                "resolved": True,
                "resource_uuid": document.get("resource_uuid"),
                "resource_uri": document.get("resource_uri"),
                "trace_tag": document.get("trace_tag"),
                "title": document.get("title"),
                "relation": "grounds_answer",
                "related_resources": list(document.get("related_resources", [])),
            }
        )

    for tag in reasoning_only_tags:
        citation_id = f"reasoning:{tag}"
        nodes.append({"id": citation_id, "type": "reasoning_citation", "label": tag})
        edges.append({"source": "answer", "target": citation_id, "relation": "mentions_in_reasoning"})
        document = docs_by_tag.get(tag)
        if document is not None:
            edges.append({"source": citation_id, "target": _resource_id(document), "relation": "references_resource"})

    nodes.extend(related_resources.values())

    return {
        "available": True,
        "answer_resource_lineage": answer_resource_lineage,
        "cited_resources": [item for item in answer_resource_lineage if item["resolved"]],
        "unresolved_citations": unresolved_citations,
        "reasoning_only_citations": reasoning_only_tags,
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "retrieved_resource_count": len(retrieved_docs),
            "cited_resource_count": sum(1 for item in answer_resource_lineage if item["resolved"]),
            "related_resource_count": len(related_resources),
            "unresolved_citation_count": len(unresolved_citations),
            "reasoning_only_citation_count": len(reasoning_only_tags),
        },
    }


def build_mcp_attribution_summary(
    answer_resource_lineage: list[dict[str, Any]],
    unsupported_citation_tags: list[str],
) -> dict[str, Any]:
    """Summarize attribution using stable MCP resource identities."""
    cited_resource_uuids = [item["resource_uuid"] for item in answer_resource_lineage if item.get("resource_uuid")]
    unsupported_resource_uuids = [
        item["resource_uuid"]
        for item in answer_resource_lineage
        if item["tag"] in set(unsupported_citation_tags) and item.get("resource_uuid")
    ]
    return {
        "cited_resource_uuids": cited_resource_uuids,
        "cited_resource_uris": [item["resource_uri"] for item in answer_resource_lineage if item.get("resource_uri")],
        "cited_trace_tags": [item["trace_tag"] for item in answer_resource_lineage if item.get("trace_tag")],
        "unsupported_resource_uuids": unsupported_resource_uuids,
        "unsupported_citation_tags": list(unsupported_citation_tags),
    }


def _unique_tags_from_blocks(blocks: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for block in blocks:
        for tag in extract_citation_tags(block or ""):
            if tag in seen:
                continue
            seen.add(tag)
            ordered.append(tag)
    return ordered


def _resource_id(document: dict[str, Any]) -> str:
    return str(document.get("resource_uuid") or document.get("resource_uri") or document["tag"])


def _resource_node(document: dict[str, Any], *, cited: bool) -> dict[str, Any]:
    return {
        "id": _resource_id(document),
        "type": "resource",
        "label": str(document.get("title") or document.get("resource_uri") or document["tag"]),
        "tag": str(document["tag"]),
        "resource_uuid": document.get("resource_uuid"),
        "resource_uri": document.get("resource_uri"),
        "trace_tag": document.get("trace_tag"),
        "resource_kind": document.get("resource_kind"),
        "cited": cited,
    }
