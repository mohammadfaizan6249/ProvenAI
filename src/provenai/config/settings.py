"""Project settings loader."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


def load_settings(path: str | Path = "configs/project.yaml") -> dict[str, Any]:
    """Load the project YAML configuration as a plain dictionary."""
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")

    try:
        import yaml
    except ImportError:
        return _basic_yaml_load(text)

    return yaml.safe_load(text)


def apply_runtime_overrides(
    settings: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a deep-copied settings object with runtime overrides applied."""
    runtime_settings = deepcopy(settings)
    if not overrides:
        return runtime_settings

    _merge_overrides(runtime_settings, overrides)
    return runtime_settings


def _basic_yaml_load(text: str) -> dict[str, Any]:
    """Parse the small indentation-based YAML subset used by this project."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue

        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        key, _, value = stripped.partition(":")
        if not _:
            raise ValueError(f"Invalid config line: {raw_line}")

        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        clean_key = key.strip()
        clean_value = value.strip()
        if clean_value == "":
            child: dict[str, Any] = {}
            parent[clean_key] = child
            stack.append((indent, child))
            continue

        parent[clean_key] = _parse_scalar(clean_value)

    return root


def _merge_overrides(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Recursively merge override values into a nested settings dictionary."""
    for key, value in overrides.items():
        if value is None:
            continue
        if isinstance(value, dict):
            existing = target.get(key)
            if existing is None:
                target[key] = {}
                existing = target[key]
            if not isinstance(existing, dict):
                raise TypeError(f"Cannot merge nested overrides into non-dict setting '{key}'.")
            _merge_overrides(existing, value)
            continue
        target[key] = value


def _parse_scalar(value: str) -> Any:
    """Convert plain scalar config values to Python primitives."""
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        pass

    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in {'"', "'"}
    ):
        return value[1:-1]

    return value
