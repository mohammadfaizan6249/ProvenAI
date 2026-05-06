"""Pure-Python helpers for the ProvenAI MCP surface."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from provenai.config.settings import load_settings
from provenai.mcp.tracing import load_trace_graph, load_trace_session_status
from provenai.retrieval.corpus import load_json


def sdk_is_available() -> bool:
    """Return whether the Python MCP SDK is importable."""
    return importlib.util.find_spec("mcp") is not None


def build_tool_catalog() -> list[dict[str, str]]:
    """Describe the current tools exposed by the ProvenAI MCP server."""
    return [
        {
            "name": "ping",
            "description": "Return a simple liveness response from the ProvenAI MCP server.",
        },
        {
            "name": "get_phase1_status",
            "description": "Summarize the current Phase 1 MCP foundation and local dataset readiness.",
        },
        {
            "name": "get_dataset_manifest_summary",
            "description": "Return a concise summary of the processed HotpotQA manifest when available.",
        },
        {
            "name": "get_example",
            "description": "Load one processed HotpotQA example by example id.",
        },
        {
            "name": "get_supporting_facts",
            "description": "Load the supporting facts and titles for one HotpotQA example.",
        },
        {
            "name": "get_example_evidence_document",
            "description": "Load one evidence document embedded in a processed HotpotQA example.",
        },
        {
            "name": "get_evidence_document",
            "description": "Load one indexed HotpotQA evidence document by corpus id.",
        },
        {
            "name": "search_hotpotqa",
            "description": "Run HotpotQA retrieval against the current Phase 2 index and return top-k evidence.",
        },
        {
            "name": "get_trace_session_status",
            "description": "Return the latest MCP trace session metadata and file paths.",
        },
        {
            "name": "get_trace_graph",
            "description": "Return the latest trace graph linking MCP requests to stable resource UUIDs.",
        },
    ]


def build_resource_catalog() -> list[dict[str, str]]:
    """Describe the current resources exposed by the ProvenAI MCP server."""
    return [
        {
            "uri": "provenai://foundation/server",
            "description": "MCP server identity, transport, and current implementation scope.",
        },
        {
            "uri": "provenai://foundation/tools",
            "description": "Catalog of the Phase 1 tools currently exposed by the server.",
        },
        {
            "uri": "provenai://foundation/resources",
            "description": "Catalog of the Phase 1 resources currently exposed by the server.",
        },
        {
            "uri": "provenai://foundation/tracing",
            "description": "Latest JSON-RPC trace session metadata, output paths, and counters.",
        },
        {
            "uri": "provenai://foundation/trace-graph",
            "description": "Latest trace graph linking requests, queries, and stable resource UUIDs.",
        },
        {
            "uri": "hotpotqa://manifest",
            "description": "Processed HotpotQA manifest available to the dataset-backed provider.",
        },
        {
            "uri": "hotpotqa://example/{example_id}",
            "description": "One processed HotpotQA example loaded by example id.",
        },
        {
            "uri": "hotpotqa://supporting-facts/{example_id}",
            "description": "Supporting facts and titles for one HotpotQA example.",
        },
        {
            "uri": "hotpotqa://example-evidence/{example_id}/{doc_index}",
            "description": "One evidence document embedded in a processed HotpotQA example.",
        },
        {
            "uri": "hotpotqa://evidence/{corpus_id}",
            "description": "One indexed HotpotQA evidence document loaded by corpus id.",
        },
        {
            "uri": "hotpotqa://evidence/{backend}/{corpus_id}",
            "description": "One indexed HotpotQA evidence document loaded by corpus id for a specific backend.",
        },
    ]


def build_phase1_status(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Build a status payload without importing the MCP SDK."""
    settings = load_settings(settings_path)
    mcp_settings = settings.get("mcp", {})
    manifest_path = _manifest_path_from_settings(settings)
    manifest_exists = manifest_path.exists()
    manifest = load_json(manifest_path) if manifest_exists else {}
    trace_status = load_trace_session_status(settings_path)

    return {
        "phase": "phase5_explainability_integration",
        "project": settings["project"]["name"],
        "dataset_variant": settings["project"]["dataset_variant"],
        "server_name": mcp_settings.get("server_name", "ProvenAI MCP"),
        "transport": mcp_settings.get("transport", "stdio"),
        "sdk_available": sdk_is_available(),
        "scope": {
            "implemented": (
                "Real MCP server foundation with dataset-backed HotpotQA resources, "
                "persisted JSON-RPC tracing, stable resource UUIDs, a trace graph, "
                "and report/dashboard explainability integration."
            ),
            "next_phase": "Future work: route evaluation runs through a live MCP host end to end.",
        },
        "paths": {
            "processed_data_dir": settings["paths"]["processed_data_dir"],
            "reports_dir": settings["paths"]["reports_dir"],
            "manifest_path": str(manifest_path),
        },
        "dataset_readiness": {
            "manifest_exists": manifest_exists,
            "dev_small_examples": int(manifest.get("dev_small_examples", 0)) if manifest_exists else 0,
            "total_examples": int(manifest.get("total_examples", 0)) if manifest_exists else 0,
            "total_evidence_documents": int(manifest.get("total_evidence_documents", 0))
            if manifest_exists
            else 0,
        },
        "trace_status": trace_status,
        "trace_graph_status": load_trace_graph(settings_path),
        "resource_catalog": build_resource_catalog(),
        "tool_catalog": build_tool_catalog(),
    }


def build_server_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the core server metadata as a JSON resource."""
    status = build_phase1_status(settings_path)
    payload = {
        "server_name": status["server_name"],
        "project": status["project"],
        "dataset_variant": status["dataset_variant"],
        "transport": status["transport"],
        "sdk_available": status["sdk_available"],
        "scope": status["scope"],
    }
    return _to_json_text(payload)


def build_tools_resource_payload() -> str:
    """Serialize the tool catalog as a JSON resource."""
    return _to_json_text({"tools": build_tool_catalog()})


def build_resources_resource_payload() -> str:
    """Serialize the resource catalog as a JSON resource."""
    return _to_json_text({"resources": build_resource_catalog()})


def load_trace_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the latest trace session metadata as a JSON resource."""
    return _to_json_text(load_trace_session_status(settings_path))


def load_trace_graph_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the latest trace graph as a JSON resource."""
    return _to_json_text(load_trace_graph(settings_path))


def load_manifest_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the processed HotpotQA manifest as a JSON resource."""
    settings = load_settings(settings_path)
    manifest_path = _manifest_path_from_settings(settings)
    if not manifest_path.exists():
        payload = {
            "available": False,
            "message": (
                "Processed HotpotQA manifest is missing. Run Phase 1 preparation before "
                "using dataset-backed MCP resources."
            ),
            "manifest_path": str(manifest_path),
        }
        return _to_json_text(payload)

    manifest = load_json(manifest_path)
    payload = {
        "available": True,
        "manifest_path": str(manifest_path),
        "manifest": manifest,
    }
    return _to_json_text(payload)


def get_dataset_manifest_summary(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Return a concise summary of the processed manifest for tool output."""
    settings = load_settings(settings_path)
    manifest_path = _manifest_path_from_settings(settings)
    if not manifest_path.exists():
        return {
            "available": False,
            "manifest_path": str(manifest_path),
            "message": "Processed HotpotQA manifest not found.",
        }

    manifest = load_json(manifest_path)
    prepared_splits = manifest.get("prepared_splits", {})
    split_summary = {
        split: {
            "examples": int(payload.get("examples", 0)),
            "evidence_documents": int(payload.get("evidence_documents", 0)),
        }
        for split, payload in prepared_splits.items()
    }
    return {
        "available": True,
        "manifest_path": str(manifest_path),
        "dataset_variant": manifest.get("dataset_variant"),
        "dev_small_examples": int(manifest.get("dev_small_examples", 0)),
        "total_examples": int(manifest.get("total_examples", 0)),
        "total_evidence_documents": int(manifest.get("total_evidence_documents", 0)),
        "prepared_splits": split_summary,
    }


def get_trace_session_status(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Return the latest trace session metadata for tool output."""
    return load_trace_session_status(settings_path)


def get_trace_graph(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Return the latest Phase 4 trace graph for tool output."""
    return load_trace_graph(settings_path)


def _manifest_path_from_settings(settings: dict[str, Any]) -> Path:
    """Resolve the processed manifest path from project settings."""
    return Path(settings["paths"]["processed_data_dir"]) / "manifest.json"


def _to_json_text(payload: dict[str, Any]) -> str:
    """Serialize a JSON payload for text-based MCP resources."""
    return json.dumps(payload, indent=2, ensure_ascii=True)
