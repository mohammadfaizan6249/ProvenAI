"""Launch the ProvenAI MCP server."""

from __future__ import annotations

import argparse

from provenai.mcp.server import run_server


def main() -> None:
    """Parse CLI args and start the MCP server."""
    parser = argparse.ArgumentParser(description="Run the ProvenAI MCP server.")
    parser.add_argument(
        "--settings-path",
        default="configs/project.yaml",
        help="Path to the ProvenAI YAML settings file.",
    )
    parser.add_argument(
        "--transport",
        default="stdio",
        help="MCP transport to use. Defaults to stdio for local host integrations.",
    )
    args = parser.parse_args()
    try:
        run_server(settings_path=args.settings_path, transport=args.transport)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
