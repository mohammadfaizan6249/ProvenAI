"""Protocol-level tracing helpers for the ProvenAI MCP server."""

from __future__ import annotations

import json
from hashlib import sha1
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import MethodType
from typing import Any
from uuid import uuid4

from provenai.config.settings import load_settings


class MCPTraceRecorder:
    """Persist JSON-RPC request/response traces for one MCP server session."""

    def __init__(self, settings_path: str | Path = "configs/project.yaml") -> None:
        settings = load_settings(settings_path)
        mcp_settings = settings.get("mcp", {})
        reports_dir = Path(settings["paths"]["reports_dir"])
        trace_dir_value = mcp_settings.get("trace_dir", reports_dir / "mcp_traces")
        self.trace_enabled = bool(mcp_settings.get("trace_enabled", True))
        self.payload_char_limit = int(mcp_settings.get("trace_payload_char_limit", 4000))
        self.transport = mcp_settings.get("transport", "stdio")
        self.trace_dir = Path(trace_dir_value)
        self.session_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.raw_trace_path = self.trace_dir / f"{self.session_id}.jsonl"
        self.audit_trace_path = self.trace_dir / f"{self.session_id}_audit.jsonl"
        self.graph_path = self.trace_dir / f"{self.session_id}_graph.json"
        self.latest_session_path = self.trace_dir / "latest_session.json"
        self._lock = Lock()
        self._stats = {
            "jsonrpc_interactions": 0,
            "audited_operations": 0,
            "errors": 0,
        }
        self._graph_nodes: dict[str, dict[str, Any]] = {}
        self._graph_edges: dict[tuple[str, str, str], dict[str, Any]] = {}

        if self.trace_enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            self._write_graph()
            self._write_latest_summary()

    def summary(self) -> dict[str, Any]:
        """Return the current trace session metadata."""
        return {
            "available": self.trace_enabled,
            "session_id": self.session_id,
            "created_at_utc": self.created_at,
            "transport": self.transport,
            "trace_dir": str(self.trace_dir),
            "raw_trace_path": str(self.raw_trace_path),
            "audit_trace_path": str(self.audit_trace_path),
            "graph_path": str(self.graph_path),
            "payload_char_limit": self.payload_char_limit,
            "stats": dict(self._stats),
            "graph_summary": {
                "nodes": len(self._graph_nodes),
                "edges": len(self._graph_edges),
            },
        }

    def record_jsonrpc_interaction(
        self,
        *,
        request_id: str | int | None,
        method: str,
        params: Any,
        response: Any = None,
        error: BaseException | dict[str, Any] | None = None,
        duration_ms: float | None = None,
    ) -> None:
        """Append one protocol interaction to the trace log."""
        if not self.trace_enabled:
            return

        request_envelope = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": self._json_safe(params),
        }
        response_payload = self._json_safe(response)
        error_payload = self._json_safe(error)
        ok = error is None and not _looks_like_error_response(response)

        raw_record = {
            "trace_kind": "jsonrpc_interaction",
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "session_id": self.session_id,
            "transport": self.transport,
            "request_id": request_id,
            "method": method,
            "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
            "ok": ok,
            "request": request_envelope,
            "response": self._build_response_envelope(request_id, response_payload, error_payload),
        }

        audit_record = self._build_audit_record(
            request_id=request_id,
            method=method,
            params=params,
            response=response_payload,
            error=error_payload,
            duration_ms=duration_ms,
            ok=ok,
        )

        with self._lock:
            self._append_jsonl(self.raw_trace_path, raw_record)
            self._stats["jsonrpc_interactions"] += 1
            if audit_record is not None:
                self._append_jsonl(self.audit_trace_path, audit_record)
                self._stats["audited_operations"] += 1
            if not ok:
                self._stats["errors"] += 1
            self._update_graph(
                request_id=request_id,
                method=method,
                params=request_envelope["params"],
                response=response_payload,
                ok=ok,
                duration_ms=duration_ms,
            )
            self._write_graph()
            self._write_latest_summary()

    def _build_response_envelope(
        self,
        request_id: str | int | None,
        response_payload: Any,
        error_payload: Any,
    ) -> dict[str, Any]:
        envelope = {
            "jsonrpc": "2.0",
            "id": request_id,
        }
        if error_payload is not None:
            envelope["error"] = error_payload
        elif _looks_like_error_response(response_payload):
            envelope["error"] = response_payload
        else:
            envelope["result"] = response_payload
        return envelope

    def _build_audit_record(
        self,
        *,
        request_id: str | int | None,
        method: str,
        params: Any,
        response: Any,
        error: Any,
        duration_ms: float | None,
        ok: bool,
    ) -> dict[str, Any] | None:
        safe_params = self._json_safe(params)
        if method == "tools/call":
            name = safe_params.get("name") if isinstance(safe_params, dict) else None
            arguments = safe_params.get("arguments") if isinstance(safe_params, dict) else None
            return {
                "audit_kind": "tool_call",
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "session_id": self.session_id,
                "request_id": request_id,
                "tool_name": name,
                "arguments": arguments,
                "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
                "ok": ok,
                "response_preview": self._truncate_preview(response),
                "error": error,
            }

        if method == "resources/read":
            uri = safe_params.get("uri") if isinstance(safe_params, dict) else None
            return {
                "audit_kind": "resource_read",
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "session_id": self.session_id,
                "request_id": request_id,
                "resource_uri": uri,
                "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
                "ok": ok,
                "response_preview": self._truncate_preview(response),
                "error": error,
            }

        return None

    def _truncate_preview(self, payload: Any) -> str:
        text = json.dumps(self._json_safe(payload), ensure_ascii=True, sort_keys=True)
        if len(text) <= self.payload_char_limit:
            return text
        return text[: self.payload_char_limit - 3] + "..."

    def _write_latest_summary(self) -> None:
        self.latest_session_path.write_text(
            json.dumps(self.summary(), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )

    def _write_graph(self) -> None:
        self.graph_path.write_text(
            json.dumps(self.graph_payload(), indent=2, ensure_ascii=True),
            encoding="utf-8",
        )

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def graph_payload(self) -> dict[str, Any]:
        """Return the current trace graph."""
        nodes = sorted(self._graph_nodes.values(), key=lambda item: (item["type"], item["id"]))
        edges = sorted(
            self._graph_edges.values(),
            key=lambda item: (item["source"], item["relation"], item["target"]),
        )
        return {
            "available": self.trace_enabled,
            "session_id": self.session_id,
            "created_at_utc": self.created_at,
            "nodes": nodes,
            "edges": edges,
            "summary": {
                "node_count": len(nodes),
                "edge_count": len(edges),
                "resource_node_count": sum(1 for node in nodes if node["type"] == "resource"),
                "request_node_count": sum(1 for node in nodes if node["type"] in {"tool_call", "resource_read", "jsonrpc_request"}),
                "query_node_count": sum(1 for node in nodes if node["type"] == "query"),
            },
        }

    def _update_graph(
        self,
        *,
        request_id: str | int | None,
        method: str,
        params: Any,
        response: Any,
        ok: bool,
        duration_ms: float | None,
    ) -> None:
        request_node = _build_request_node(method=method, request_id=request_id, params=params, ok=ok, duration_ms=duration_ms)
        self._graph_nodes[request_node["id"]] = request_node

        query_node = _build_query_node(method=method, params=params)
        if query_node is not None:
            self._graph_nodes[query_node["id"]] = query_node
            self._add_edge(query_node["id"], request_node["id"], "submitted_as")

        resource_refs, relation_edges = _extract_resource_graph_components(response)
        request_relation = _request_to_resource_relation(method=method, params=params)
        for reference in resource_refs.values():
            self._graph_nodes[reference["resource_uuid"]] = {
                "id": reference["resource_uuid"],
                "type": "resource",
                "label": reference.get("label") or reference.get("resource_uri"),
                "resource_uuid": reference["resource_uuid"],
                "resource_uri": reference["resource_uri"],
                "trace_tag": reference.get("trace_tag"),
                "resource_kind": reference.get("resource_kind"),
            }
            self._add_edge(request_node["id"], reference["resource_uuid"], request_relation)

        for source_uuid, target_uuid, relation in relation_edges:
            if source_uuid in resource_refs and target_uuid in resource_refs:
                self._add_edge(source_uuid, target_uuid, relation)

    def _add_edge(self, source: str, target: str, relation: str) -> None:
        key = (source, target, relation)
        if key in self._graph_edges:
            return
        self._graph_edges[key] = {
            "source": source,
            "target": target,
            "relation": relation,
        }

    def _json_safe(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): self._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe(item) for item in value]
        if hasattr(value, "model_dump"):
            return self._json_safe(value.model_dump(mode="json"))
        if isinstance(value, BaseException):
            return {
                "type": value.__class__.__name__,
                "message": str(value),
            }
        return repr(value)


def install_jsonrpc_tracing(server: Any, recorder: MCPTraceRecorder) -> None:
    """Wrap the low-level MCP request handler so request/response pairs are persisted."""
    if not recorder.trace_enabled:
        return
    if getattr(server, "_provenai_jsonrpc_tracing_installed", False):
        return

    lowlevel_server = server._mcp_server
    original_handle_request = lowlevel_server._handle_request

    async def traced_handle_request(
        self: Any,
        message: Any,
        req: Any,
        session: Any,
        lifespan_context: Any,
        raise_exceptions: bool,
    ) -> None:
        started = perf_counter()
        captured_response: dict[str, Any] = {}
        original_respond = message.respond

        async def traced_respond(response: Any) -> None:
            captured_response["payload"] = response
            await original_respond(response)

        message.respond = traced_respond
        method = getattr(req, "method", type(req).__name__)
        params = getattr(req, "params", None)

        try:
            await original_handle_request(message, req, session, lifespan_context, raise_exceptions)
        except BaseException as exc:
            recorder.record_jsonrpc_interaction(
                request_id=getattr(message, "request_id", None),
                method=method,
                params=params,
                error=exc,
                duration_ms=(perf_counter() - started) * 1000,
            )
            raise

        recorder.record_jsonrpc_interaction(
            request_id=getattr(message, "request_id", None),
            method=method,
            params=params,
            response=captured_response.get("payload"),
            duration_ms=(perf_counter() - started) * 1000,
        )

    lowlevel_server._handle_request = MethodType(traced_handle_request, lowlevel_server)
    server._provenai_jsonrpc_tracing_installed = True
    server._provenai_trace_recorder = recorder


def load_trace_session_status(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Load the latest trace session summary if one exists."""
    settings = load_settings(settings_path)
    mcp_settings = settings.get("mcp", {})
    reports_dir = Path(settings["paths"]["reports_dir"])
    trace_dir_value = mcp_settings.get("trace_dir", reports_dir / "mcp_traces")
    trace_enabled = bool(mcp_settings.get("trace_enabled", True))
    trace_dir = Path(trace_dir_value)
    latest_path = trace_dir / "latest_session.json"

    if not trace_enabled:
        return {
            "available": False,
            "enabled": False,
            "message": "MCP JSON-RPC tracing is disabled in project settings.",
            "trace_dir": str(trace_dir),
        }

    if not latest_path.exists():
        return {
            "available": False,
            "enabled": True,
            "message": "No MCP trace session has been created yet.",
            "trace_dir": str(trace_dir),
            "latest_session_path": str(latest_path),
        }

    payload = json.loads(latest_path.read_text(encoding="utf-8"))
    payload["enabled"] = True
    payload["latest_session_path"] = str(latest_path)
    return payload


def load_trace_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the latest trace session summary as a JSON resource."""
    return json.dumps(load_trace_session_status(settings_path), indent=2, ensure_ascii=True)


def load_trace_graph(settings_path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Load the latest trace graph if one exists."""
    settings = load_settings(settings_path)
    mcp_settings = settings.get("mcp", {})
    reports_dir = Path(settings["paths"]["reports_dir"])
    trace_dir_value = mcp_settings.get("trace_dir", reports_dir / "mcp_traces")
    trace_enabled = bool(mcp_settings.get("trace_enabled", True))
    trace_dir = Path(trace_dir_value)
    session_status = load_trace_session_status(settings_path)

    if not trace_enabled:
        return {
            "available": False,
            "enabled": False,
            "message": "MCP JSON-RPC tracing is disabled in project settings.",
            "trace_dir": str(trace_dir),
        }

    graph_path = Path(session_status.get("graph_path", trace_dir / "latest_graph.json"))
    if not graph_path.exists():
        return {
            "available": False,
            "enabled": True,
            "message": "No MCP trace graph has been created yet.",
            "trace_dir": str(trace_dir),
            "graph_path": str(graph_path),
        }

    payload = json.loads(graph_path.read_text(encoding="utf-8"))
    payload["enabled"] = True
    payload["graph_path"] = str(graph_path)
    return payload


def load_trace_graph_resource_payload(settings_path: str | Path = "configs/project.yaml") -> str:
    """Serialize the latest trace graph as a JSON resource."""
    return json.dumps(load_trace_graph(settings_path), indent=2, ensure_ascii=True)


def _build_request_node(
    *,
    method: str,
    request_id: str | int | None,
    params: Any,
    ok: bool,
    duration_ms: float | None,
) -> dict[str, Any]:
    safe_params = params if isinstance(params, dict) else {}
    if method == "tools/call":
        tool_name = safe_params.get("name", "unknown_tool")
        return {
            "id": f"request:{request_id}:{method}",
            "type": "tool_call",
            "label": tool_name,
            "request_id": request_id,
            "method": method,
            "tool_name": tool_name,
            "ok": ok,
            "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
        }
    if method == "resources/read":
        resource_uri = safe_params.get("uri", "unknown_resource")
        return {
            "id": f"request:{request_id}:{method}",
            "type": "resource_read",
            "label": resource_uri,
            "request_id": request_id,
            "method": method,
            "resource_uri": resource_uri,
            "ok": ok,
            "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
        }
    return {
        "id": f"request:{request_id}:{method}",
        "type": "jsonrpc_request",
        "label": method,
        "request_id": request_id,
        "method": method,
        "ok": ok,
        "duration_ms": round(duration_ms, 3) if duration_ms is not None else None,
    }


def _build_query_node(method: str, params: Any) -> dict[str, Any] | None:
    safe_params = params if isinstance(params, dict) else {}
    if method != "tools/call" or safe_params.get("name") != "search_hotpotqa":
        return None
    arguments = safe_params.get("arguments") or {}
    question = (arguments.get("question") or "").strip()
    if not question:
        return None
    query_id = sha1(question.encode("utf-8")).hexdigest()[:12]
    return {
        "id": f"query:{query_id}",
        "type": "query",
        "label": question,
        "question": question,
    }


def _request_to_resource_relation(method: str, params: Any) -> str:
    safe_params = params if isinstance(params, dict) else {}
    if method == "resources/read":
        return "read_resource"
    if method == "tools/call":
        tool_name = safe_params.get("name")
        if tool_name == "search_hotpotqa":
            return "retrieved_resource"
        if tool_name == "get_example":
            return "returned_example"
        if tool_name == "get_supporting_facts":
            return "returned_supporting_facts"
        if tool_name == "get_example_evidence_document":
            return "returned_example_evidence"
        if tool_name == "get_evidence_document":
            return "returned_evidence_document"
    return "returned_resource"


def _extract_resource_graph_components(payload: Any) -> tuple[dict[str, dict[str, Any]], set[tuple[str, str, str]]]:
    resource_refs: dict[str, dict[str, Any]] = {}
    relation_edges: set[tuple[str, str, str]] = set()

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
            return
        if not isinstance(value, dict):
            return

        reference = _resource_reference_from_dict(value)
        if reference is not None:
            resource_refs[reference["resource_uuid"]] = reference
            for related in value.get("related_resources", []):
                normalized_related = _resource_reference_from_dict(related)
                if normalized_related is None:
                    continue
                resource_refs[normalized_related["resource_uuid"]] = normalized_related
                relation_edges.add(
                    (
                        reference["resource_uuid"],
                        normalized_related["resource_uuid"],
                        str(related.get("relation", "related_to")),
                    )
                )

        for nested in value.values():
            visit(nested)

    visit(payload)
    return resource_refs, relation_edges


def _resource_reference_from_dict(payload: dict[str, Any]) -> dict[str, Any] | None:
    metadata = payload.get("resource_metadata")
    if isinstance(metadata, dict) and metadata.get("resource_uuid") and metadata.get("resource_uri"):
        return {
            "resource_uuid": metadata["resource_uuid"],
            "resource_uri": metadata["resource_uri"],
            "trace_tag": metadata.get("trace_tag"),
            "resource_kind": metadata.get("resource_kind"),
            "label": payload.get("title") or payload.get("question") or metadata["resource_uri"],
        }
    if payload.get("resource_uuid") and payload.get("resource_uri"):
        return {
            "resource_uuid": payload["resource_uuid"],
            "resource_uri": payload["resource_uri"],
            "trace_tag": payload.get("trace_tag"),
            "resource_kind": payload.get("resource_kind"),
            "label": payload.get("title") or payload.get("resource_uri"),
        }
    return None


def _looks_like_error_response(payload: Any) -> bool:
    if payload is None:
        return False
    if payload.__class__.__name__ == "ErrorData":
        return True
    if isinstance(payload, dict):
        return {"code", "message"}.issubset(payload.keys())
    return False
