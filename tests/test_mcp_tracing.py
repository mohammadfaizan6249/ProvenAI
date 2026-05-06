import asyncio
import json
from pathlib import Path

from provenai.mcp.tracing import (
    MCPTraceRecorder,
    install_jsonrpc_tracing,
    load_trace_graph,
    load_trace_session_status,
)


def write_settings(tmp_path: Path) -> Path:
    settings_path = tmp_path / "project.yaml"
    settings_path.write_text(
        "\n".join(
            [
                "project:",
                "  name: ProvenAI",
                "  task: explainable_multi_hop_qa",
                "  dataset_variant: distractor",
                "mcp:",
                "  server_name: ProvenAI MCP",
                "  transport: stdio",
                "  trace_enabled: true",
                f"  trace_dir: {tmp_path / 'reports' / 'mcp_traces'}",
                "  trace_payload_char_limit: 120",
                "paths:",
                f"  processed_data_dir: {tmp_path / 'processed'}",
                f"  reports_dir: {tmp_path / 'reports'}",
            ]
        ),
        encoding="utf-8",
    )
    return settings_path


def test_trace_recorder_writes_raw_and_audit_logs(tmp_path: Path) -> None:
    settings_path = write_settings(tmp_path)
    recorder = MCPTraceRecorder(settings_path)

    recorder.record_jsonrpc_interaction(
        request_id="req-1",
        method="tools/call",
        params={"name": "ping", "arguments": {}},
        response={"content": [{"type": "text", "text": "ok"}]},
        duration_ms=12.5,
    )

    raw_lines = recorder.raw_trace_path.read_text(encoding="utf-8").strip().splitlines()
    audit_lines = recorder.audit_trace_path.read_text(encoding="utf-8").strip().splitlines()
    raw_record = json.loads(raw_lines[0])
    audit_record = json.loads(audit_lines[0])

    assert raw_record["method"] == "tools/call"
    assert raw_record["response"]["result"]["content"][0]["text"] == "ok"
    assert audit_record["audit_kind"] == "tool_call"
    assert audit_record["tool_name"] == "ping"


def test_trace_status_reads_latest_session_summary(tmp_path: Path) -> None:
    settings_path = write_settings(tmp_path)
    recorder = MCPTraceRecorder(settings_path)

    status = load_trace_session_status(settings_path)

    assert status["available"] is True
    assert status["session_id"] == recorder.session_id
    assert status["stats"]["jsonrpc_interactions"] == 0
    assert status["graph_summary"]["nodes"] == 0


def test_install_jsonrpc_tracing_wraps_lowlevel_request_handler(tmp_path: Path) -> None:
    settings_path = write_settings(tmp_path)
    recorder = MCPTraceRecorder(settings_path)

    class DummyMessage:
        def __init__(self) -> None:
            self.request_id = "req-9"
            self.sent = None

        async def respond(self, response: object) -> None:
            self.sent = response

    class DummyRequest:
        method = "resources/read"
        params = {"uri": "hotpotqa://manifest"}

    class DummyLowLevelServer:
        async def _handle_request(
            self,
            message: DummyMessage,
            req: DummyRequest,
            session: object,
            lifespan_context: object,
            raise_exceptions: bool,
        ) -> None:
            await message.respond({"contents": [{"uri": req.params["uri"]}]})

    class DummyFastMCP:
        def __init__(self) -> None:
            self._mcp_server = DummyLowLevelServer()

    server = DummyFastMCP()
    install_jsonrpc_tracing(server, recorder)
    message = DummyMessage()

    asyncio.run(server._mcp_server._handle_request(message, DummyRequest(), None, None, False))

    raw_record = json.loads(recorder.raw_trace_path.read_text(encoding="utf-8").splitlines()[0])
    audit_record = json.loads(recorder.audit_trace_path.read_text(encoding="utf-8").splitlines()[0])

    assert raw_record["request_id"] == "req-9"
    assert raw_record["method"] == "resources/read"
    assert audit_record["audit_kind"] == "resource_read"
    assert audit_record["resource_uri"] == "hotpotqa://manifest"


def test_trace_graph_captures_query_and_resource_lineage(tmp_path: Path) -> None:
    settings_path = write_settings(tmp_path)
    recorder = MCPTraceRecorder(settings_path)

    recorder.record_jsonrpc_interaction(
        request_id="req-search",
        method="tools/call",
        params={
            "name": "search_hotpotqa",
            "arguments": {
                "question": "Who is Scott Derrickson?",
            },
        },
        response={
            "results": [
                {
                    "title": "Scott Derrickson",
                    "resource_uri": "hotpotqa://evidence/sentence_transformers/corpus_1",
                    "resource_uuid": "uuid-corpus-1",
                    "trace_tag": "PVR-AAAA",
                    "resource_kind": "hotpotqa_index_evidence",
                    "related_resources": [
                        {
                            "resource_uri": "hotpotqa://example/example_1",
                            "resource_uuid": "uuid-example-1",
                            "trace_tag": "PVR-BBBB",
                            "resource_kind": "hotpotqa_example",
                            "relation": "retrieved_from_example",
                        }
                    ],
                }
            ]
        },
        duration_ms=8.0,
    )

    graph = load_trace_graph(settings_path)
    node_ids = {node["id"] for node in graph["nodes"]}
    edge_tuples = {(edge["source"], edge["target"], edge["relation"]) for edge in graph["edges"]}

    assert graph["available"] is True
    assert "query:" in next(node_id for node_id in node_ids if node_id.startswith("query:"))
    assert "uuid-corpus-1" in node_ids
    assert ("request:req-search:tools/call", "uuid-corpus-1", "retrieved_resource") in edge_tuples
    assert ("uuid-corpus-1", "uuid-example-1", "retrieved_from_example") in edge_tuples
