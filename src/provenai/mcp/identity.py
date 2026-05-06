"""Stable resource identity helpers for ProvenAI MCP resources."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid5


PROVENAI_RESOURCE_NAMESPACE = UUID("6df50ec2-20df-4e53-b835-eac5ee779a41")


def build_example_resource_metadata(dataset_variant: str, example_id: str) -> dict[str, Any]:
    """Return stable identity metadata for one processed HotpotQA example."""
    uri = f"hotpotqa://example/{example_id}"
    return _build_resource_metadata(
        resource_kind="hotpotqa_example",
        dataset_variant=dataset_variant,
        resource_uri=uri,
        identity_fields={"example_id": example_id},
    )


def build_supporting_facts_resource_metadata(dataset_variant: str, example_id: str) -> dict[str, Any]:
    """Return stable identity metadata for one supporting-facts bundle."""
    uri = f"hotpotqa://supporting-facts/{example_id}"
    return _build_resource_metadata(
        resource_kind="hotpotqa_supporting_facts",
        dataset_variant=dataset_variant,
        resource_uri=uri,
        identity_fields={"example_id": example_id},
    )


def build_example_evidence_resource_metadata(
    dataset_variant: str,
    example_id: str,
    doc_index: int,
) -> dict[str, Any]:
    """Return stable identity metadata for one evidence document embedded in an example."""
    uri = f"hotpotqa://example-evidence/{example_id}/{int(doc_index)}"
    return _build_resource_metadata(
        resource_kind="hotpotqa_example_evidence",
        dataset_variant=dataset_variant,
        resource_uri=uri,
        identity_fields={"example_id": example_id, "doc_index": int(doc_index)},
    )


def build_index_evidence_resource_metadata(
    dataset_variant: str,
    corpus_id: str,
    backend: str,
) -> dict[str, Any]:
    """Return stable identity metadata for one indexed evidence document."""
    uri = f"hotpotqa://evidence/{backend}/{corpus_id}"
    return _build_resource_metadata(
        resource_kind="hotpotqa_index_evidence",
        dataset_variant=dataset_variant,
        resource_uri=uri,
        identity_fields={"corpus_id": corpus_id, "backend": backend},
    )


def attach_resource_metadata(
    payload: dict[str, Any],
    metadata: dict[str, Any],
    *,
    related_resources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach a stable identity block to a resource payload."""
    enriched = dict(payload)
    enriched["resource_metadata"] = metadata
    enriched["resource_uuid"] = metadata["resource_uuid"]
    enriched["resource_uri"] = metadata["resource_uri"]
    enriched["trace_tag"] = metadata["trace_tag"]
    enriched["resource_kind"] = metadata["resource_kind"]
    if related_resources:
        enriched["related_resources"] = related_resources
    return enriched


def build_resource_reference(
    metadata: dict[str, Any],
    *,
    relation: str,
    title: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a compact related-resource reference."""
    payload = {
        "resource_uuid": metadata["resource_uuid"],
        "resource_uri": metadata["resource_uri"],
        "trace_tag": metadata["trace_tag"],
        "resource_kind": metadata["resource_kind"],
        "relation": relation,
    }
    if title:
        payload["title"] = title
    if extra:
        payload.update(extra)
    return payload


def _build_resource_metadata(
    *,
    resource_kind: str,
    dataset_variant: str,
    resource_uri: str,
    identity_fields: dict[str, Any],
) -> dict[str, Any]:
    canonical_identity = {
        "resource_kind": resource_kind,
        "dataset_variant": dataset_variant,
        "resource_uri": resource_uri,
        "identity_fields": identity_fields,
    }
    resource_uuid = uuid5(
        PROVENAI_RESOURCE_NAMESPACE,
        json.dumps(canonical_identity, sort_keys=True, ensure_ascii=True),
    )
    return {
        "resource_uuid": str(resource_uuid),
        "trace_tag": f"PVR-{resource_uuid.hex[:12].upper()}",
        "resource_kind": resource_kind,
        "dataset_variant": dataset_variant,
        "resource_uri": resource_uri,
        "identity_fields": identity_fields,
    }
