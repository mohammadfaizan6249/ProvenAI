"""Real MCP server surface for ProvenAI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from provenai.mcp.foundation import (
    build_phase1_status,
    build_resources_resource_payload,
    build_server_resource_payload,
    build_tools_resource_payload,
    get_dataset_manifest_summary as build_dataset_manifest_summary,
    get_trace_graph as build_trace_graph,
    get_trace_session_status as build_trace_session_status,
    load_manifest_resource_payload,
    load_trace_graph_resource_payload,
    load_trace_resource_payload,
)
from provenai.mcp.provider import HotpotQAMCPProvider
from provenai.mcp.tracing import MCPTraceRecorder, install_jsonrpc_tracing


def create_server(settings_path: str | Path = "configs/project.yaml") -> Any:
    """Create the ProvenAI MCP server using lazy MCP SDK imports."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - exercised in CLI tests instead
        raise RuntimeError(_missing_sdk_message()) from exc

    trace_recorder = MCPTraceRecorder(settings_path)
    status = build_phase1_status(settings_path)
    provider = HotpotQAMCPProvider(settings_path)
    server = FastMCP(
        status["server_name"],
        instructions=(
            "Phase 5 ProvenAI MCP surface. This server exposes dataset-backed HotpotQA "
            "resources, retrieval tools, persisted JSON-RPC tracing, and stable resource "
            "lineage on top of the earlier foundation metadata."
        ),
    )
    install_jsonrpc_tracing(server, trace_recorder)

    @server.tool()
    def ping() -> dict[str, Any]:
        """Return a liveness payload for the MCP host."""
        return {
            "ok": True,
            "server_name": status["server_name"],
            "phase": status["phase"],
        }

    @server.tool()
    def get_phase1_status() -> dict[str, Any]:
        """Return the current MCP status."""
        return build_phase1_status(settings_path)

    @server.tool()
    def get_dataset_manifest_summary() -> dict[str, Any]:
        """Return a concise summary of the processed HotpotQA manifest."""
        return build_dataset_manifest_summary(settings_path)

    @server.tool()
    def get_trace_session_status() -> dict[str, Any]:
        """Return the current trace session metadata."""
        return build_trace_session_status(settings_path)

    @server.tool()
    def get_trace_graph() -> dict[str, Any]:
        """Return the current trace graph."""
        return build_trace_graph(settings_path)

    @server.tool()
    def get_example(example_id: str) -> dict[str, Any]:
        """Return one processed HotpotQA example."""
        return provider.get_example(example_id)

    @server.tool()
    def get_supporting_facts(example_id: str) -> dict[str, Any]:
        """Return supporting facts for one HotpotQA example."""
        return provider.get_supporting_facts(example_id)

    @server.tool()
    def get_example_evidence_document(example_id: str, doc_index: int) -> dict[str, Any]:
        """Return one evidence document embedded in a processed HotpotQA example."""
        return provider.get_example_evidence_document(example_id, doc_index)

    @server.tool()
    def get_evidence_document(corpus_id: str, backend: str | None = None) -> dict[str, Any]:
        """Return one indexed evidence document by corpus id."""
        return provider.get_evidence_document(corpus_id, backend=backend)

    @server.tool()
    def search_hotpotqa(
        question: str,
        top_k: int | None = None,
        backend: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval over the indexed HotpotQA corpus."""
        return provider.search(question, top_k=top_k, backend=backend)

    @server.resource("provenai://foundation/server")
    def foundation_server() -> str:
        """Return server metadata and current scope."""
        return build_server_resource_payload(settings_path)

    @server.resource("provenai://foundation/tools")
    def foundation_tools() -> str:
        """Return the current tool catalog."""
        return build_tools_resource_payload()

    @server.resource("provenai://foundation/resources")
    def foundation_resources() -> str:
        """Return the current resource catalog."""
        return build_resources_resource_payload()

    @server.resource("provenai://foundation/tracing")
    def foundation_tracing() -> str:
        """Return the latest JSON-RPC trace session metadata."""
        return load_trace_resource_payload(settings_path)

    @server.resource("hotpotqa://manifest")
    def hotpotqa_manifest() -> str:
        """Return the processed HotpotQA manifest."""
        return load_manifest_resource_payload(settings_path)

    @server.resource("hotpotqa://example/{example_id}")
    def hotpotqa_example(example_id: str) -> str:
        """Return one processed HotpotQA example."""
        return _to_json_text(provider.get_example(example_id))

    @server.resource("hotpotqa://supporting-facts/{example_id}")
    def hotpotqa_supporting_facts(example_id: str) -> str:
        """Return supporting facts for one HotpotQA example."""
        return _to_json_text(provider.get_supporting_facts(example_id))

    @server.resource("provenai://foundation/trace-graph")
    def foundation_trace_graph() -> str:
        """Return the latest trace graph."""
        return load_trace_graph_resource_payload(settings_path)

    @server.resource("hotpotqa://example-evidence/{example_id}/{doc_index}")
    def hotpotqa_example_evidence(example_id: str, doc_index: str) -> str:
        """Return one evidence document embedded in a processed HotpotQA example."""
        return _to_json_text(provider.get_example_evidence_document(example_id, int(doc_index)))

    @server.resource("hotpotqa://evidence/{corpus_id}")
    def hotpotqa_evidence(corpus_id: str) -> str:
        """Return one indexed HotpotQA evidence document."""
        return _to_json_text(provider.get_evidence_document(corpus_id))

    @server.resource("hotpotqa://evidence/{backend}/{corpus_id}")
    def hotpotqa_evidence_with_backend(backend: str, corpus_id: str) -> str:
        """Return one indexed HotpotQA evidence document for a specific backend."""
        return _to_json_text(provider.get_evidence_document(corpus_id, backend=backend))

    return server


def run_server(settings_path: str | Path = "configs/project.yaml", transport: str = "stdio") -> None:
    """Run the ProvenAI MCP server."""
    server = create_server(settings_path)
    server.run(transport=transport)


def _missing_sdk_message() -> str:
    """Return a clear runtime error for missing MCP dependencies."""
    return (
        "The Python MCP SDK is not installed. Install project dependencies again so "
        "the new 'mcp' package from pyproject.toml is available."
    )


def _to_json_text(payload: dict[str, Any]) -> str:
    """Serialize a JSON payload for text-based MCP resources."""
    import json

    return json.dumps(payload, indent=2, ensure_ascii=True)
