import json
from pathlib import Path

from provenai.mcp.foundation import (
    build_phase1_status,
    build_resource_catalog,
    build_tool_catalog,
    get_dataset_manifest_summary,
    get_trace_graph,
    get_trace_session_status,
    load_manifest_resource_payload,
)
from provenai.mcp.server import _missing_sdk_message


def write_settings(tmp_path: Path, processed_dir: Path) -> Path:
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
                "paths:",
                f"  processed_data_dir: {processed_dir}",
                f"  reports_dir: {tmp_path / 'reports'}",
            ]
        ),
        encoding="utf-8",
    )
    return settings_path


def test_phase1_status_reports_manifest_readiness(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    manifest = {
        "dataset_variant": "distractor",
        "dev_small_examples": 250,
        "total_examples": 97852,
        "total_evidence_documents": 973367,
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    settings_path = write_settings(tmp_path, processed_dir)

    status = build_phase1_status(settings_path)

    assert status["phase"] == "phase5_explainability_integration"
    assert status["dataset_readiness"]["manifest_exists"] is True
    assert status["dataset_readiness"]["total_examples"] == 97852
    assert status["server_name"] == "ProvenAI MCP"
    assert status["trace_status"]["enabled"] is True
    assert status["trace_graph_status"]["enabled"] is True


def test_manifest_resource_payload_returns_unavailable_message_when_missing(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    settings_path = write_settings(tmp_path, processed_dir)

    payload = json.loads(load_manifest_resource_payload(settings_path))

    assert payload["available"] is False
    assert "missing" in payload["message"].lower()


def test_dataset_manifest_summary_compacts_split_counts(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    manifest = {
        "dataset_variant": "distractor",
        "dev_small_examples": 250,
        "total_examples": 100,
        "total_evidence_documents": 200,
        "prepared_splits": {
            "train": {"examples": 90, "evidence_documents": 180},
            "validation": {"examples": 10, "evidence_documents": 20},
        },
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    settings_path = write_settings(tmp_path, processed_dir)

    summary = get_dataset_manifest_summary(settings_path)

    assert summary["available"] is True
    assert summary["prepared_splits"]["train"]["examples"] == 90
    assert summary["prepared_splits"]["validation"]["evidence_documents"] == 20


def test_catalogs_expose_foundation_surfaces() -> None:
    resource_uris = {item["uri"] for item in build_resource_catalog()}
    tool_names = {item["name"] for item in build_tool_catalog()}

    assert "provenai://foundation/server" in resource_uris
    assert "provenai://foundation/tracing" in resource_uris
    assert "provenai://foundation/trace-graph" in resource_uris
    assert "hotpotqa://manifest" in resource_uris
    assert "hotpotqa://example-evidence/{example_id}/{doc_index}" in resource_uris
    assert "ping" in tool_names
    assert "get_phase1_status" in tool_names
    assert "get_trace_session_status" in tool_names
    assert "get_trace_graph" in tool_names
    assert "get_example_evidence_document" in tool_names


def test_trace_status_reports_missing_session_until_server_starts(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    settings_path = write_settings(tmp_path, processed_dir)

    trace_status = get_trace_session_status(settings_path)

    assert trace_status["available"] is False
    assert trace_status["enabled"] is True
    assert "no mcp trace session" in trace_status["message"].lower()


def test_trace_graph_reports_missing_graph_until_server_starts(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    settings_path = write_settings(tmp_path, processed_dir)

    trace_graph = get_trace_graph(settings_path)

    assert trace_graph["available"] is False
    assert trace_graph["enabled"] is True
    assert "no mcp trace graph" in trace_graph["message"].lower()


def test_missing_sdk_message_mentions_mcp_sdk() -> None:
    assert "mcp" in _missing_sdk_message().lower()
