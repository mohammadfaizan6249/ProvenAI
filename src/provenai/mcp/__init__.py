"""MCP foundation modules for ProvenAI."""

from provenai.mcp.client import call_tool, read_resource
from provenai.mcp.foundation import (
    build_phase1_status,
    build_resource_catalog,
    build_tool_catalog,
    get_trace_graph,
    get_trace_session_status,
    load_manifest_resource_payload,
)
from provenai.mcp.identity import (
    build_example_evidence_resource_metadata,
    build_example_resource_metadata,
    build_index_evidence_resource_metadata,
    build_supporting_facts_resource_metadata,
)
from provenai.mcp.lineage import build_mcp_attribution_summary, build_trace_map
from provenai.mcp.provider import HotpotQAMCPProvider
from provenai.mcp.tracing import MCPTraceRecorder, load_trace_graph, load_trace_session_status

__all__ = [
    "HotpotQAMCPProvider",
    "MCPTraceRecorder",
    "build_phase1_status",
    "build_example_evidence_resource_metadata",
    "build_example_resource_metadata",
    "build_index_evidence_resource_metadata",
    "build_mcp_attribution_summary",
    "build_resource_catalog",
    "build_supporting_facts_resource_metadata",
    "build_tool_catalog",
    "build_trace_map",
    "call_tool",
    "get_trace_graph",
    "get_trace_session_status",
    "load_manifest_resource_payload",
    "load_trace_graph",
    "load_trace_session_status",
    "read_resource",
]
