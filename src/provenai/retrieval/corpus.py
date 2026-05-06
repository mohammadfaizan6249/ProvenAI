"""Corpus loading and canonicalization helpers for Phase 2 retrieval."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows from disk."""
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        rows.append(row)
    return rows


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield JSONL rows from disk without loading the whole file into memory."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def count_jsonl_rows(path: Path) -> int:
    """Count JSONL rows without materializing them."""
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_corpus_sqlite_projection(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Persist the canonical corpus into a row-indexed SQLite projection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        cursor = connection.cursor()
        cursor.execute("DROP TABLE IF EXISTS corpus_fts")
        cursor.execute("DROP TABLE IF EXISTS corpus_documents")
        cursor.execute(
            """
            CREATE TABLE corpus_documents (
                row_index INTEGER PRIMARY KEY,
                corpus_id TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                sentence_count INTEGER NOT NULL,
                supporting_fact_hits INTEGER NOT NULL,
                source_splits TEXT NOT NULL,
                source_example_ids TEXT NOT NULL,
                source_doc_ids TEXT NOT NULL
            )
            """
        )
        fts_enabled = _create_corpus_fts_table(cursor)
        inserted = 0
        for row_index, row in enumerate(rows):
            title = str(row.get("title", ""))
            text = str(row.get("text", ""))
            cursor.execute(
                """
                INSERT INTO corpus_documents (
                    row_index,
                    corpus_id,
                    title,
                    text,
                    sentence_count,
                    supporting_fact_hits,
                    source_splits,
                    source_example_ids,
                    source_doc_ids
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row_index,
                    row["corpus_id"],
                    title,
                    text,
                    int(row.get("sentence_count", 0)),
                    int(row.get("supporting_fact_hits", 0)),
                    json.dumps(row.get("source_splits", []), ensure_ascii=True),
                    json.dumps(row.get("source_example_ids", []), ensure_ascii=True),
                    json.dumps(row.get("source_doc_ids", []), ensure_ascii=True),
                ),
            )
            if fts_enabled:
                cursor.execute(
                    """
                    INSERT INTO corpus_fts (row_index, title, text)
                    VALUES (?, ?, ?)
                    """,
                    (row_index, title, text),
                )
            inserted += 1
        cursor.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_corpus_documents_corpus_id ON corpus_documents(corpus_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_corpus_documents_title ON corpus_documents(title)"
        )
        connection.commit()
    return inserted


def count_sqlite_rows(path: Path) -> int:
    """Count corpus rows stored in the SQLite projection."""
    with sqlite3.connect(path) as connection:
        cursor = connection.cursor()
        result = cursor.execute("SELECT COUNT(*) FROM corpus_documents").fetchone()
    return int(result[0]) if result else 0


def fetch_sqlite_corpus_rows(path: Path, row_indices: list[int]) -> list[dict[str, Any]]:
    """Fetch a small set of corpus rows by FAISS row index from SQLite."""
    if not row_indices:
        return []

    placeholders = ", ".join("?" for _ in row_indices)
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        cursor = connection.cursor()
        fetched = cursor.execute(
            f"""
            SELECT
                row_index,
                corpus_id,
                title,
                text,
                sentence_count,
                supporting_fact_hits,
                source_splits,
                source_example_ids,
                source_doc_ids
            FROM corpus_documents
            WHERE row_index IN ({placeholders})
            """,
            tuple(row_indices),
        ).fetchall()

    rows_by_index: dict[int, dict[str, Any]] = {}
    for row in fetched:
        rows_by_index[int(row["row_index"])] = {
            "corpus_id": row["corpus_id"],
            "title": row["title"],
            "text": row["text"],
            "sentence_count": int(row["sentence_count"]),
            "supporting_fact_hits": int(row["supporting_fact_hits"]),
            "source_splits": json.loads(row["source_splits"]),
            "source_example_ids": json.loads(row["source_example_ids"]),
            "source_doc_ids": json.loads(row["source_doc_ids"]),
        }
    return [rows_by_index[row_index] for row_index in row_indices if row_index in rows_by_index]


def fetch_sqlite_title_matches(path: Path, titles: list[str], limit: int) -> list[int]:
    """Fetch row indices whose titles exactly match candidate phrases."""
    normalized_titles = [title.strip().lower() for title in titles if title.strip()]
    if not normalized_titles or limit <= 0:
        return []

    seen: set[int] = set()
    row_indices: list[int] = []
    with sqlite3.connect(path) as connection:
        cursor = connection.cursor()
        for title in normalized_titles:
            rows = cursor.execute(
                """
                SELECT row_index
                FROM corpus_documents
                WHERE lower(title) = ?
                LIMIT ?
                """,
                (title, limit),
            ).fetchall()
            for (row_index,) in rows:
                row_index = int(row_index)
                if row_index in seen:
                    continue
                seen.add(row_index)
                row_indices.append(row_index)
                if len(row_indices) >= limit:
                    return row_indices
    return row_indices


def fetch_sqlite_lexical_matches(path: Path, query: str, limit: int) -> list[int]:
    """Fetch row indices using SQLite FTS when available, with a title fallback."""
    if not query.strip() or limit <= 0:
        return []

    with sqlite3.connect(path) as connection:
        cursor = connection.cursor()
        if _sqlite_table_exists(cursor, "corpus_fts"):
            try:
                rows = cursor.execute(
                    """
                    SELECT row_index
                    FROM corpus_fts
                    WHERE corpus_fts MATCH ?
                    ORDER BY bm25(corpus_fts, 5.0, 1.0)
                    LIMIT ?
                    """,
                    (query, limit),
                ).fetchall()
                return [int(row_index) for (row_index,) in rows]
            except sqlite3.OperationalError:
                pass

        terms = _extract_terms_from_lexical_query(query)
        seen: set[int] = set()
        row_indices: list[int] = []
        for term in terms:
            rows = cursor.execute(
                """
                SELECT row_index
                FROM corpus_documents
                WHERE lower(title) LIKE ?
                LIMIT ?
                """,
                (f"%{term}%", limit),
            ).fetchall()
            for (row_index,) in rows:
                row_index = int(row_index)
                if row_index in seen:
                    continue
                seen.add(row_index)
                row_indices.append(row_index)
                if len(row_indices) >= limit:
                    return row_indices
    return row_indices


def load_processed_examples(processed_dir: Path, variant: str, split: str) -> list[dict[str, Any]]:
    """Load normalized examples for a split."""
    return load_jsonl(processed_dir / f"hotpotqa_{variant}_{split}_examples.jsonl")


def load_processed_evidence(processed_dir: Path, variant: str, split: str) -> list[dict[str, Any]]:
    """Load flattened evidence rows for a split."""
    return load_jsonl(processed_dir / f"hotpotqa_{variant}_{split}_evidence.jsonl")


def canonicalize_evidence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate evidence rows into a canonical retrieval corpus."""
    by_key: dict[str, dict[str, Any]] = {}
    for row in rows:
        title = row["title"].strip()
        text = row["text"].strip()
        key = make_document_key(title=title, text=text)
        if key not in by_key:
            by_key[key] = {
                "corpus_id": key,
                "title": title,
                "text": text,
                "sentence_count": int(row["sentence_count"]),
                "source_splits": sorted({row["split"]}),
                "source_example_ids": [row["example_id"]],
                "source_doc_ids": [row["doc_id"]],
                "supporting_fact_hits": int(bool(row["is_supporting_fact_title"])),
            }
            continue

        current = by_key[key]
        current["sentence_count"] = max(current["sentence_count"], int(row["sentence_count"]))
        current["supporting_fact_hits"] += int(bool(row["is_supporting_fact_title"]))
        if row["split"] not in current["source_splits"]:
            current["source_splits"].append(row["split"])
            current["source_splits"].sort()
        if row["example_id"] not in current["source_example_ids"]:
            current["source_example_ids"].append(row["example_id"])
        if row["doc_id"] not in current["source_doc_ids"]:
            current["source_doc_ids"].append(row["doc_id"])

    return sorted(by_key.values(), key=lambda row: row["corpus_id"])


def make_document_key(title: str, text: str) -> str:
    """Create a stable ID for a canonical document."""
    payload = f"{title}\n{text}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def build_corpus_stats(
    canonical_rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize corpus size and deduplication effects."""
    total_source_rows = len(source_rows)
    unique_rows = len(canonical_rows)
    return {
        "source_rows": total_source_rows,
        "canonical_rows": unique_rows,
        "duplicates_removed": total_source_rows - unique_rows,
        "avg_sentence_count": (
            sum(row["sentence_count"] for row in canonical_rows) / unique_rows if unique_rows else 0.0
        ),
    }


def _create_corpus_fts_table(cursor: sqlite3.Cursor) -> bool:
    """Create an FTS table for lexical fallback when supported by SQLite."""
    try:
        cursor.execute(
            """
            CREATE VIRTUAL TABLE corpus_fts USING fts5(
                row_index UNINDEXED,
                title,
                text
            )
            """
        )
    except sqlite3.OperationalError:
        return False
    return True


def _sqlite_table_exists(cursor: sqlite3.Cursor, table_name: str) -> bool:
    """Check whether a SQLite table exists."""
    row = cursor.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _extract_terms_from_lexical_query(query: str) -> list[str]:
    """Extract usable lowercase terms from an FTS-style query string."""
    terms = re.findall(r'"([^"]+)"|([A-Za-z0-9]+)', query.lower())
    flattened = []
    seen: set[str] = set()
    for phrase, token in terms:
        value = (phrase or token).strip()
        if len(value) < 3 or value in seen or value == "or":
            continue
        seen.add(value)
        flattened.append(value)
    return flattened
