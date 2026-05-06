from pathlib import Path

import pytest

from provenai.retrieval.corpus import (
    build_corpus_stats,
    canonicalize_evidence_rows,
    fetch_sqlite_corpus_rows,
    fetch_sqlite_lexical_matches,
    fetch_sqlite_title_matches,
    write_corpus_sqlite_projection,
)
from provenai.retrieval.diagnostics import compute_supporting_fact_title_recall
from provenai.retrieval.embeddings import build_embedder
from provenai.retrieval.search import _build_lexical_query, _extract_title_like_phrases, _rank_hybrid_candidates
from provenai.retrieval.verify import verify_phase2_outputs


def test_canonicalize_evidence_rows_deduplicates_documents() -> None:
    rows = [
        {
            "example_id": "a",
            "split": "train",
            "doc_id": "a_0",
            "title": "Doc",
            "text": "Same text",
            "sentence_count": 2,
            "is_supporting_fact_title": True,
        },
        {
            "example_id": "b",
            "split": "validation",
            "doc_id": "b_0",
            "title": "Doc",
            "text": "Same text",
            "sentence_count": 2,
            "is_supporting_fact_title": False,
        },
    ]

    canonical = canonicalize_evidence_rows(rows)

    assert len(canonical) == 1
    assert canonical[0]["supporting_fact_hits"] == 1
    assert canonical[0]["source_splits"] == ["train", "validation"]


def test_build_corpus_stats_reports_duplicate_reduction() -> None:
    canonical = [{"sentence_count": 2}, {"sentence_count": 4}]
    source = [{}, {}, {}]

    stats = build_corpus_stats(canonical, source)

    assert stats["source_rows"] == 3
    assert stats["canonical_rows"] == 2
    assert stats["duplicates_removed"] == 1


def test_compute_supporting_fact_title_recall_returns_expected_values() -> None:
    queries = [
        {"supporting_fact_titles": ["A", "B"]},
        {"supporting_fact_titles": ["C"]},
    ]
    retrieved = [["A", "Z"], ["X", "Y"]]

    metrics = compute_supporting_fact_title_recall(queries, retrieved)

    assert metrics["mean_supporting_fact_title_recall"] == 0.25
    assert metrics["hit_rate"] == 0.5


def test_apply_corpus_limit_caps_rows_when_requested() -> None:
    pytest.importorskip("numpy")
    from provenai.retrieval.indexing import _apply_corpus_limit

    rows = [
        {"corpus_id": "a"},
        {"corpus_id": "b"},
        {"corpus_id": "c"},
    ]

    assert _apply_corpus_limit(rows, 0) == rows
    assert _apply_corpus_limit(rows, 2) == rows[:2]


def test_verify_phase2_outputs_accepts_matching_artifacts(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    variant = "distractor"
    backend = "hashing"
    prefix = f"hotpotqa_{variant}_{backend}"

    (tmp_path / f"{prefix}_corpus.jsonl").write_text(
        '{"corpus_id":"1"}\n{"corpus_id":"2"}\n',
        encoding="utf-8",
    )
    write_corpus_sqlite_projection(
        tmp_path / f"{prefix}_corpus.sqlite",
        [
            {
                "corpus_id": "1",
                "title": "Doc 1",
                "text": "Text 1",
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["a"],
                "source_doc_ids": ["a_0"],
            },
            {
                "corpus_id": "2",
                "title": "Doc 2",
                "text": "Text 2",
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["b"],
                "source_doc_ids": ["b_0"],
            },
        ],
    )

    np.save(tmp_path / f"{prefix}_embeddings.npy", np.zeros((2, 8), dtype="float32"))

    (tmp_path / f"{prefix}.faiss").write_bytes(b"index")
    (tmp_path / f"{prefix}_diagnostics.json").write_text(
        '{"top_k":10,"metrics":{"mean_supporting_fact_title_recall":0.3}}',
        encoding="utf-8",
    )
    (tmp_path / f"{prefix}_metadata.json").write_text(
        '{"corpus_stats":{"canonical_rows":2}}',
        encoding="utf-8",
    )

    summary = verify_phase2_outputs(tmp_path, variant, backend)

    assert summary["corpus_rows"] == 2
    assert summary["vector_dim"] == 8


def test_verify_phase2_outputs_accepts_skipped_diagnostics(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    variant = "distractor"
    backend = "sentence_transformers"
    prefix = f"hotpotqa_{variant}_{backend}"

    (tmp_path / f"{prefix}_corpus.jsonl").write_text(
        '{"corpus_id":"1"}\n{"corpus_id":"2"}\n',
        encoding="utf-8",
    )
    write_corpus_sqlite_projection(
        tmp_path / f"{prefix}_corpus.sqlite",
        [
            {
                "corpus_id": "1",
                "title": "Doc 1",
                "text": "Text 1",
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["a"],
                "source_doc_ids": ["a_0"],
            },
            {
                "corpus_id": "2",
                "title": "Doc 2",
                "text": "Text 2",
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["b"],
                "source_doc_ids": ["b_0"],
            },
        ],
    )
    np.save(tmp_path / f"{prefix}_embeddings.npy", np.zeros((2, 8), dtype="float32"))
    (tmp_path / f"{prefix}.faiss").write_bytes(b"index")
    (tmp_path / f"{prefix}_diagnostics.json").write_text(
        '{"status":"skipped","top_k":10,"metrics":{"mean_supporting_fact_title_recall":null,"hit_rate":null}}',
        encoding="utf-8",
    )
    (tmp_path / f"{prefix}_metadata.json").write_text(
        '{"corpus_stats":{"canonical_rows":2}}',
        encoding="utf-8",
    )

    summary = verify_phase2_outputs(tmp_path, variant, backend)

    assert summary["corpus_rows"] == 2
    assert summary["diagnostics_status"] == "skipped"
    assert summary["mean_supporting_fact_title_recall"] is None


def test_build_phase2_index_applies_runtime_overrides_and_progress(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from provenai.retrieval import build_index as build_index_module

    seen = {}
    messages = []

    def fake_build_phase2_index_artifacts(settings, progress_callback=None):
        seen["backend"] = settings["retrieval"]["embedding_backend"]
        if progress_callback is not None:
            progress_callback("Starting build")
            progress_callback("Finished build")
        return {"corpus_rows": 1, "retrieval_metrics": {"mean_supporting_fact_title_recall": 1.0}}

    monkeypatch.setattr(
        build_index_module,
        "build_phase2_index_artifacts",
        fake_build_phase2_index_artifacts,
    )

    result = build_index_module.build_phase2_index(
        {
            "paths": {"index_dir": str(tmp_path)},
            "retrieval": {"embedding_backend": "hashing"},
        },
        runtime_overrides={"retrieval": {"embedding_backend": "override-backend"}},
        progress_callback=messages.append,
    )

    assert seen["backend"] == "override-backend"
    assert messages == ["Starting build", "Finished build"]
    assert result["corpus_rows"] == 1


def test_finalize_phase2_index_artifacts_writes_missing_files(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    from provenai.retrieval.build_index import finalize_phase2_index_artifacts

    variant = "distractor"
    backend = "sentence_transformers"
    prefix = f"hotpotqa_{variant}_{backend}"

    (tmp_path / f"{prefix}_corpus.jsonl").write_text(
        '{"corpus_id":"1"}\n{"corpus_id":"2"}\n',
        encoding="utf-8",
    )
    np.save(tmp_path / f"{prefix}_embeddings.npy", np.zeros((2, 8), dtype="float32"))
    (tmp_path / f"{prefix}.faiss").write_bytes(b"index")

    summary = finalize_phase2_index_artifacts(
        {
            "paths": {"index_dir": str(tmp_path)},
            "project": {"dataset_variant": variant},
            "retrieval": {
                "embedding_backend": backend,
                "hashing_features": 1024,
                "faiss_metric": "inner_product",
                "index_splits": ["validation"],
                "evaluation_split": "validation",
                "top_k": 10,
            },
        }
    )

    assert (tmp_path / f"{prefix}_diagnostics.json").exists()
    assert (tmp_path / f"{prefix}_metadata.json").exists()
    assert (tmp_path / f"{prefix}_corpus.sqlite").exists()
    assert summary["diagnostics_status"] == "skipped"


def test_write_and_fetch_sqlite_corpus_projection_preserves_order(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "corpus.sqlite"
    write_corpus_sqlite_projection(
        sqlite_path,
        [
            {
                "corpus_id": "a",
                "title": "First",
                "text": "Alpha",
                "sentence_count": 1,
                "supporting_fact_hits": 1,
                "source_splits": ["train"],
                "source_example_ids": ["e1"],
                "source_doc_ids": ["d1"],
            },
            {
                "corpus_id": "b",
                "title": "Second",
                "text": "Beta",
                "sentence_count": 2,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["e2"],
                "source_doc_ids": ["d2"],
            },
        ],
    )

    rows = fetch_sqlite_corpus_rows(sqlite_path, [1, 0])

    assert [row["title"] for row in rows] == ["Second", "First"]
    assert rows[0]["source_example_ids"] == ["e2"]


def test_fetch_sqlite_title_matches_finds_exact_titles(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "corpus.sqlite"
    write_corpus_sqlite_projection(
        sqlite_path,
        [
            {
                "corpus_id": "a",
                "title": "Wilmslow Show",
                "text": "Held at Wilmslow High School.",
                "sentence_count": 1,
                "supporting_fact_hits": 1,
                "source_splits": ["validation"],
                "source_example_ids": ["e1"],
                "source_doc_ids": ["d1"],
            },
            {
                "corpus_id": "b",
                "title": "Wilmslow High School",
                "text": "A designated Centre of Excellence.",
                "sentence_count": 1,
                "supporting_fact_hits": 1,
                "source_splits": ["validation"],
                "source_example_ids": ["e1"],
                "source_doc_ids": ["d2"],
            },
        ],
    )

    matches = fetch_sqlite_title_matches(sqlite_path, ["Wilmslow Show"], limit=5)

    assert matches == [0]


def test_fetch_sqlite_lexical_matches_uses_fts_when_available(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "corpus.sqlite"
    write_corpus_sqlite_projection(
        sqlite_path,
        [
            {
                "corpus_id": "a",
                "title": "Wilmslow Show",
                "text": "Held at Wilmslow High School.",
                "sentence_count": 1,
                "supporting_fact_hits": 1,
                "source_splits": ["validation"],
                "source_example_ids": ["e1"],
                "source_doc_ids": ["d1"],
            },
            {
                "corpus_id": "b",
                "title": "Another Festival",
                "text": "No school designation here.",
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_splits": ["validation"],
                "source_example_ids": ["e2"],
                "source_doc_ids": ["d2"],
            },
        ],
    )

    matches = fetch_sqlite_lexical_matches(sqlite_path, '"wilmslow show" OR school', limit=5)

    assert matches
    assert matches[0] == 0


def test_extract_title_like_phrases_and_build_lexical_query() -> None:
    phrases = _extract_title_like_phrases(
        "The school in which the Wilmslow Show is held is designated as what?"
    )
    query = _build_lexical_query(
        "The school in which the Wilmslow Show is held is designated as what?",
        phrases,
    )

    assert "wilmslow show" in phrases
    assert '"wilmslow show"' in query
    assert "school" in query


def test_rank_hybrid_candidates_prioritizes_exact_title_matches() -> None:
    ranked = _rank_hybrid_candidates(
        question="The school in which the Wilmslow Show is held is designated as what?",
        dense_candidates=[(10, 0, 0.4), (11, 1, 0.3)],
        lexical_candidates=[11],
        exact_title_matches=[42],
        limit=3,
    )

    assert ranked[0] == 42


def test_build_embedder_constructs_sentence_transformer_backend(monkeypatch) -> None:
    import sys
    import types

    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")

    class FakeTokenizer:
        def __init__(self, model_name):
            self.model_name = model_name

        def __call__(self, texts, padding, truncation, return_tensors):
            assert self.model_name == "sentence-transformers/all-MiniLM-L6-v2"
            assert padding is True
            assert truncation is True
            assert return_tensors == "pt"
            assert texts == ["a", "b"]
            return {
                "input_ids": torch.tensor([[1, 2], [3, 4]]),
                "attention_mask": torch.tensor([[1, 1], [1, 1]]),
            }

    class FakeModel:
        def __init__(self, model_name):
            self.model_name = model_name
            self.eval_called = False

        def eval(self):
            self.eval_called = True

        def __call__(self, **encoded):
            assert self.model_name == "sentence-transformers/all-MiniLM-L6-v2"
            return types.SimpleNamespace(
                last_hidden_state=torch.tensor(
                    [
                        [[1.0, 0.0], [1.0, 0.0]],
                        [[0.0, 1.0], [0.0, 1.0]],
                    ]
                )
            )

    fake_module = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda model_name: FakeTokenizer(model_name)),
        AutoModel=types.SimpleNamespace(from_pretrained=lambda model_name: FakeModel(model_name)),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)

    embedder = build_embedder(
        backend="sentence_transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=16,
    )
    vectors = embedder.encode(["a", "b"])

    assert vectors.shape == (2, 2)


def test_build_embedder_reuses_cached_instance(monkeypatch) -> None:
    import sys
    import types

    pytest.importorskip("torch")

    class FakeTokenizer:
        def __call__(self, texts, padding, truncation, max_length, return_tensors):
            return {"attention_mask": None}

    class FakeModel:
        def eval(self):
            return None

    created = {"count": 0}

    def build_tokenizer(model_name):
        created["count"] += 1
        return FakeTokenizer()

    def build_model(model_name):
        return FakeModel()

    fake_module = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=build_tokenizer),
        AutoModel=types.SimpleNamespace(from_pretrained=build_model),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_module)

    first = build_embedder(
        backend="sentence_transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=16,
    )
    second = build_embedder(
        backend="sentence_transformers",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=16,
    )

    assert first is second
    assert created["count"] == 1
