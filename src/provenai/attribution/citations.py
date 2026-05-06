"""Citation parsing and formatting helpers."""

from __future__ import annotations

import re


def extract_citation_tags(text: str) -> list[str]:
    """Extract unique citation tags like [R0] from text in order."""
    seen = set()
    ordered = []
    for match in re.findall(r"\[(R\d+)\]", text):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def format_tag(tag: str) -> str:
    """Convert `R0` into `[R0]`."""
    return f"[{tag}]"

