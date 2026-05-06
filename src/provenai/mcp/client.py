"""Client helpers for calling the local ProvenAI MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

def call_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    settings_path: str | Path = "configs/project.yaml",
) -> dict[str, Any]:
    """Call one ProvenAI MCP tool and return a parsed JSON payload."""
    return asyncio.run(
        _call_tool_async(
            tool_name=tool_name,
            arguments=arguments,
            settings_path=settings_path,
        )
    )


def read_resource(
    resource_uri: str,
    settings_path: str | Path = "configs/project.yaml",
) -> dict[str, Any]:
    """Read one ProvenAI MCP resource and return a parsed JSON payload."""
    return asyncio.run(
        _read_resource_async(
            resource_uri=resource_uri,
            settings_path=settings_path,
        )
    )


async def _call_tool_async(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    settings_path: str | Path = "configs/project.yaml",
) -> dict[str, Any]:
    """Call one MCP tool using a fresh stdio session."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import stdio_client

    server_parameters = _build_stdio_server_parameters(settings_path)
    async with stdio_client(server_parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments or {})
    return _parse_tool_result(result)


async def _read_resource_async(
    resource_uri: str,
    settings_path: str | Path = "configs/project.yaml",
) -> dict[str, Any]:
    """Read one MCP resource using a fresh stdio session."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import stdio_client

    server_parameters = _build_stdio_server_parameters(settings_path)
    async with stdio_client(server_parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.read_resource(resource_uri)
    return _parse_resource_result(result)


def _build_stdio_server_parameters(settings_path: str | Path) -> Any:
    """Create stdio server parameters for the local ProvenAI MCP server."""
    from mcp.client.stdio import StdioServerParameters

    repo_root = _resolve_repo_root()
    launch_env = os.environ.copy()
    launch_env["PYTHONPATH"] = _build_pythonpath(repo_root)
    return StdioServerParameters(
        command=sys.executable,
        args=[
            "scripts/run_mcp_server.py",
            "--settings-path",
            str(settings_path),
            "--transport",
            "stdio",
        ],
        cwd=str(repo_root),
        env=launch_env,
    )


def _build_pythonpath(repo_root: Path) -> str:
    """Ensure the spawned MCP server can import the local src package."""
    src_path = str(repo_root / "src")
    existing = os.environ.get("PYTHONPATH", "")
    if not existing:
        return src_path
    segments = [segment for segment in existing.split(os.pathsep) if segment]
    if src_path not in segments:
        segments.insert(0, src_path)
    return os.pathsep.join(segments)


def _resolve_repo_root() -> Path:
    """Resolve the repository root from the local module path."""
    return Path(__file__).resolve().parents[3]


def _parse_tool_result(result: Any) -> dict[str, Any]:
    """Parse an MCP CallToolResult into a plain dictionary."""
    if getattr(result, "structuredContent", None):
        return dict(result.structuredContent)

    content = getattr(result, "content", []) or []
    if not content:
        raise ValueError("MCP tool result did not include structured content.")
    text = getattr(content[0], "text", "")
    return _parse_json_text(text, context="tool")


def _parse_resource_result(result: Any) -> dict[str, Any]:
    """Parse an MCP ReadResourceResult into a plain dictionary."""
    contents = getattr(result, "contents", []) or []
    if not contents:
        raise ValueError("MCP resource result did not include any contents.")
    text = getattr(contents[0], "text", "")
    return _parse_json_text(text, context="resource")


def _parse_json_text(text: str, context: str) -> dict[str, Any]:
    """Deserialize a JSON text payload emitted by the ProvenAI MCP server."""
    if not text:
        raise ValueError(f"MCP {context} result did not include text content.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON from MCP {context} result.") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"Expected MCP {context} result to be a JSON object.")
    return payload
