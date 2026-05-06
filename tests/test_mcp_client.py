import os
from types import SimpleNamespace

from provenai.mcp.client import _build_pythonpath, _parse_resource_result, _parse_tool_result


def test_parse_tool_result_prefers_structured_content() -> None:
    payload = _parse_tool_result(
        SimpleNamespace(
            structuredContent={"question": "Who is Chiranjeevi?"},
            content=[SimpleNamespace(text='{"ignored": true}')],
        )
    )

    assert payload["question"] == "Who is Chiranjeevi?"


def test_parse_resource_result_reads_json_text() -> None:
    payload = _parse_resource_result(
        SimpleNamespace(
            contents=[
                SimpleNamespace(
                    text='{"resource_uri": "hotpotqa://manifest", "available": true}'
                )
            ]
        )
    )

    assert payload["resource_uri"] == "hotpotqa://manifest"
    assert payload["available"] is True


def test_build_pythonpath_keeps_existing_entries(monkeypatch, tmp_path) -> None:
    src_root = tmp_path / "repo"
    src_root.mkdir()
    monkeypatch.setenv("PYTHONPATH", "/tmp/already-here")

    pythonpath = _build_pythonpath(src_root)

    assert pythonpath.split(os.pathsep)[0] == str(src_root / "src")
    assert "/tmp/already-here" in pythonpath
