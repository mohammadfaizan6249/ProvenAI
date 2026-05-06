from pathlib import Path

from provenai.config.settings import apply_runtime_overrides
from provenai.evaluation import runner
from provenai.attribution.citations import extract_citation_tags
from provenai.models.llm import (
    _backfill_answer_citations_from_sections,
    _looks_like_context_echo,
    _parse_model_output,
    _repair_parsed_answer,
    generate_answer,
)
from provenai.pipelines.context_builder import get_phase3_context
from provenai.pipelines.prompting import build_prompt
from provenai.pipelines.verify import verify_phase3_outputs


def test_extract_citation_tags_keeps_unique_order() -> None:
    assert extract_citation_tags("A [R1] and [R0] then [R1].") == ["R1", "R0"]


def test_build_prompt_includes_question_and_tags(tmp_path: Path) -> None:
    template = tmp_path / "prompt.txt"
    template.write_text("Q: {question}\n\n{retrieved_context}\n", encoding="utf-8")

    prompt = build_prompt(
        question="Who won?",
        retrieved_docs=[{"tag": "R0", "title": "Doc", "text": "Evidence text"}],
        template_path=str(template),
    )

    assert "Who won?" in prompt
    assert "[R0]" in prompt
    assert "Evidence text" in prompt


def test_generate_oracle_answer_uses_supporting_titles() -> None:
    settings = {"inference": {"backend": "oracle_cited", "max_citations": 2}}
    retrieved_docs = [
        {"tag": "R0", "title": "Noise", "text": "x"},
        {"tag": "R1", "title": "Support A", "text": "y"},
        {"tag": "R2", "title": "Support B", "text": "z"},
    ]
    gold_example = {"answer": "Correct answer", "supporting_fact_titles": ["Support A", "Support B"]}

    answer = generate_answer(
        question="Question?",
        retrieved_docs=retrieved_docs,
        settings=settings,
        gold_example=gold_example,
    )

    assert answer["final_answer"].startswith("Correct answer")
    assert answer["citations"] == ["R1", "R2"]
    assert len(answer["reasoning_chain"]) == 2


def test_parse_model_output_extracts_reasoning_chain() -> None:
    parsed = _parse_model_output(
        (
            "Reasoning Chain:\n"
            "1. Find the author document.\n"
            "2. Match the nationality evidence.\n"
            "Final Answer: J. R. R. Tolkien [R0]\n"
            "Evidence Summary: The answer uses the retrieved biography.\n"
        )
    )

    assert parsed["reasoning_chain"] == [
        "Find the author document.",
        "Match the nationality evidence.",
    ]
    assert parsed["final_answer"] == "J. R. R. Tolkien [R0]"
    assert parsed["evidence_summary"] == "The answer uses the retrieved biography."


def test_parse_model_output_handles_markdown_labels_in_any_order() -> None:
    parsed = _parse_model_output(
        (
            "**Final Answer:** specialist technology college [R1]\n"
            "**Evidence Summary:** The answer comes from the school profile.\n"
            "**Reasoning Chain:**\n"
            "1. Find the school where the show is held.\n"
            "2. Read the designation in the school description.\n"
        )
    )

    assert parsed["final_answer"] == "specialist technology college [R1]"
    assert parsed["evidence_summary"] == "The answer comes from the school profile."
    assert parsed["reasoning_chain"] == [
        "Find the school where the show is held.",
        "Read the designation in the school description.",
    ]


def test_repair_parsed_answer_infers_short_answer_from_retrieved_docs() -> None:
    parsed = {
        "reasoning_chain": [
            (
                "The resources mention that Iqbal F. Qadir was part of the flotilla that attacked "
                "the radar station in Dwarka, India."
            )
        ],
        "final_answer": "Reasoning Chain: 1. The resources mention the flotilla.",
        "evidence_summary": "The resources mention that he was part of the flotilla.",
    }
    repaired = _repair_parsed_answer(
        question=(
            "What was Iqbal F. Qadir on when he participated in an attack on a radar station "
            "located on western shore of the Okhamandal Peninsula?"
        ),
        parsed=parsed,
        retrieved_docs=[
            {
                "tag": "R0",
                "title": "Iqbal F. Qadir",
                "text": (
                    "Vice-Admiral Iqbal Fazl Quadir is a retired admiral. "
                    "He was part of the flotilla that attacked the radar station in Dwarka, India."
                ),
            }
        ],
        max_citations=2,
    )

    assert repaired["final_answer"] == "flotilla [R0]"


def test_backfill_answer_citations_from_reasoning_chain() -> None:
    final_answer, citations = _backfill_answer_citations_from_sections(
        final_answer="Jean-Claude Van Damme",
        reasoning_chain=[
            "Luc Deveraux was played by Jean-Claude Van Damme [R0].",
            "Zero Dark Thirty starred Jean-Claude Van Damme [R1].",
        ],
        evidence_summary="The answer is grounded in [R0] and [R1].",
        max_citations=2,
    )

    assert final_answer == "Jean-Claude Van Damme [R0] [R1]"
    assert citations == ["R0", "R1"]


def test_generate_extractive_baseline_returns_reasoning_chain() -> None:
    answer = generate_answer(
        question="Question?",
        retrieved_docs=[{"tag": "R0", "title": "Doc", "text": "Evidence sentence. Another one."}],
        settings={"inference": {"backend": "extractive_baseline", "max_citations": 1}},
        gold_example=None,
    )

    assert answer["citations"] == ["R0"]
    assert len(answer["reasoning_chain"]) == 2


def test_looks_like_context_echo_allows_grounded_short_answer() -> None:
    assert (
        _looks_like_context_echo(
            "Scott Derrickson is American [R1], while Ed Wood is American [R0]. Therefore, they are of the same nationality.",
            [
                {"title": "Scott Derrickson", "text": "Scott Derrickson is an American filmmaker."},
                {"title": "Ed Wood", "text": "Ed Wood was an American filmmaker."},
            ],
        )
        is False
    )


def test_looks_like_context_echo_detects_verbatim_copy() -> None:
    assert (
        _looks_like_context_echo(
            "Title: Doc Content: This is a long copied answer that repeats the source verbatim.",
            [{"title": "Doc", "text": "This is a long copied answer that repeats the source verbatim."}],
        )
        is True
    )


def test_verify_phase3_outputs_accepts_valid_report(tmp_path: Path) -> None:
    reports_dir = tmp_path
    (reports_dir / "latest_report.json").write_text(
        (
            '{"example_id":"abc","backend":"oracle_cited","final_answer":"Answer [R0]",'
            '"citations":["R0"],"retrieved_docs":[{"tag":"R0"}]}'
        ),
        encoding="utf-8",
    )

    summary = verify_phase3_outputs(reports_dir)

    assert summary["example_id"] == "abc"
    assert summary["citations"] == ["R0"]


def test_build_open_query_report_uses_free_text_question(monkeypatch) -> None:
    seen = {}

    def fake_get_phase3_context(example, settings):
        seen["example"] = example
        return [
            {
                "tag": "R0",
                "title": "Open Doc",
                "text": "Open evidence text",
                "score": 0.9,
                "sentence_count": 1,
                "supporting_fact_hits": 0,
                "source_example_ids": [],
            }
        ]

    def fake_build_prompt(question, retrieved_docs, template_path, doc_char_limit):
        seen["prompt_question"] = question
        return f"Prompt for {question}"

    def fake_generate_answer(question, retrieved_docs, settings, gold_example):
        seen["gold_example"] = gold_example
        return {
            "backend": "extractive_baseline",
            "final_answer": "Open answer [R0]",
            "citations": ["R0"],
            "evidence_summary": "Open summary",
        }

    monkeypatch.setattr(runner, "get_phase3_context", fake_get_phase3_context)
    monkeypatch.setattr(runner, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(runner, "generate_answer", fake_generate_answer)

    settings = {
        "project": {"dataset_variant": "distractor"},
        "evaluation": {"experiment_split": "validation"},
        "inference": {
            "prompt_template": "prompt.txt",
            "prompt_doc_char_limit": 100,
            "include_prompt_in_report": True,
        },
    }

    report = runner.build_open_query_report("Who wrote The Hobbit?", settings)

    assert report["query_mode"] == "open_query"
    assert report["split"] == "open_query"
    assert report["question"] == "Who wrote The Hobbit?"
    assert report["gold_answer"] == ""
    assert report["supporting_fact_titles"] == []
    assert report["citations"] == ["R0"]
    assert report["example_id"].startswith("open_query_")
    assert report["reasoning_chain"] == []
    assert seen["example"]["question"] == "Who wrote The Hobbit?"
    assert seen["gold_example"]["split"] == "open_query"


def test_get_phase3_context_uses_index_search_for_open_query(monkeypatch) -> None:
    called = {}

    def fake_search_index(question, settings):
        called["question"] = question
        return [{"tag": "R0"}]

    monkeypatch.setattr("provenai.pipelines.context_builder.search_index", fake_search_index)

    docs = get_phase3_context(
        {
            "question": "Open question?",
            "split": "open_query",
            "evidence_documents": [],
            "supporting_fact_titles": [],
        },
        {"inference": {"retrieval_mode": "example_context"}},
    )

    assert called["question"] == "Open question?"
    assert docs == [{"tag": "R0"}]


def test_get_phase3_context_uses_mcp_search_for_open_query(monkeypatch) -> None:
    called = {}

    def fake_mcp_search(question, settings):
        called["question"] = question
        called["backend"] = settings["retrieval"]["embedding_backend"]
        return [{"tag": "R0", "resource_uuid": "uuid-r0"}]

    def fail_search_index(question, settings):
        raise AssertionError("local search_index should not run when MCP context is enabled")

    monkeypatch.setattr(
        "provenai.pipelines.context_builder._search_hotpotqa_via_mcp",
        fake_mcp_search,
    )
    monkeypatch.setattr(
        "provenai.pipelines.context_builder.search_index",
        fail_search_index,
    )

    docs = get_phase3_context(
        {
            "question": "Open question?",
            "split": "open_query",
            "evidence_documents": [],
            "supporting_fact_titles": [],
        },
        {
            "mcp": {"use_for_phase3_context": True},
            "retrieval": {"top_k": 2, "embedding_backend": "sentence_transformers"},
            "inference": {"retrieval_mode": "index_search"},
        },
    )

    assert called["question"] == "Open question?"
    assert called["backend"] == "sentence_transformers"
    assert docs[0]["resource_uuid"] == "uuid-r0"


def test_get_phase3_context_uses_mcp_example_provider_for_example_context(monkeypatch) -> None:
    supporting_calls = []
    example_calls = []
    evidence_calls = []

    def fake_get_supporting_facts(example_id, settings):
        supporting_calls.append((example_id, settings["retrieval"]["top_k"]))
        return {"supporting_fact_titles": ["Support Doc"]}

    def fake_get_example(example_id, settings):
        example_calls.append((example_id, settings["retrieval"]["top_k"]))
        return {
            "example_id": example_id,
            "evidence_documents": [
                {"title": "Noise Doc", "text": "noise", "sentence_count": 1},
                {"title": "Support Doc", "text": "support", "sentence_count": 2},
            ],
        }

    def fake_get_example_evidence_document(example_id, doc_index, settings):
        evidence_calls.append((example_id, doc_index, settings["retrieval"]["top_k"]))
        titles = {0: "Noise Doc", 1: "Support Doc"}
        return {
            "title": titles[doc_index],
            "text": f"text-{doc_index}",
            "sentence_count": doc_index + 1,
            "resource_uuid": f"uuid-{doc_index}",
            "resource_uri": f"hotpotqa://example-evidence/{example_id}/{doc_index}",
            "trace_tag": f"trace-{doc_index}",
            "resource_kind": "example_evidence_document",
            "related_resources": [],
        }

    monkeypatch.setattr(
        "provenai.pipelines.context_builder._get_supporting_facts_via_mcp",
        fake_get_supporting_facts,
    )
    monkeypatch.setattr(
        "provenai.pipelines.context_builder._get_example_via_mcp",
        fake_get_example,
    )
    monkeypatch.setattr(
        "provenai.pipelines.context_builder._get_example_evidence_document_via_mcp",
        fake_get_example_evidence_document,
    )

    docs = get_phase3_context(
        {
            "example_id": "abc123",
            "question": "Question?",
            "split": "validation",
            "evidence_documents": [],
            "supporting_fact_titles": [],
        },
        {
            "mcp": {"use_for_phase3_context": True},
            "retrieval": {"top_k": 2, "embedding_backend": "sentence_transformers"},
            "inference": {"retrieval_mode": "example_context"},
        },
    )

    assert supporting_calls == [("abc123", 2)]
    assert example_calls == [("abc123", 2)]
    assert evidence_calls == [("abc123", 1, 2), ("abc123", 0, 2)]
    assert docs[0]["title"] == "Support Doc"
    assert docs[0]["supporting_fact_hits"] == 1
    assert docs[0]["resource_uuid"] == "uuid-1"
    assert docs[1]["trace_tag"] == "trace-0"


def test_apply_runtime_overrides_returns_merged_copy() -> None:
    settings = {
        "retrieval": {"top_k": 10, "embedding_backend": "hashing"},
        "ablation": {"kl_floor": 0.05},
        "inference": {"mlx_model_name": "base-model"},
    }

    merged = apply_runtime_overrides(
        settings,
        {
            "retrieval": {"top_k": 4},
            "ablation": {"kl_floor": 0.2},
            "inference": {"mlx_model_name": "override-model"},
        },
    )

    assert merged["retrieval"]["top_k"] == 4
    assert merged["ablation"]["kl_floor"] == 0.2
    assert merged["inference"]["mlx_model_name"] == "override-model"
    assert settings["retrieval"]["top_k"] == 10
    assert settings["ablation"]["kl_floor"] == 0.05


def test_build_phase3_report_applies_runtime_overrides(monkeypatch) -> None:
    seen = {}

    def fake_get_phase3_context(example, settings):
        seen["top_k"] = settings["retrieval"]["top_k"]
        seen["embedding_backend"] = settings["retrieval"]["embedding_backend"]
        return [{"tag": "R0", "title": "Doc", "text": "Evidence"}]

    def fake_build_prompt(question, retrieved_docs, template_path, doc_char_limit):
        seen["model_name"] = template_path
        return "Prompt"

    def fake_generate_answer(question, retrieved_docs, settings, gold_example):
        seen["mlx_model_name"] = settings["inference"]["mlx_model_name"]
        return {
            "backend": "extractive_baseline",
            "reasoning_chain": ["Step one", "Step two"],
            "final_answer": "Answer [R0]",
            "citations": ["R0"],
            "evidence_summary": "Summary",
        }

    monkeypatch.setattr(runner, "get_phase3_context", fake_get_phase3_context)
    monkeypatch.setattr(runner, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(runner, "generate_answer", fake_generate_answer)

    settings = {
        "project": {"dataset_variant": "distractor"},
        "mcp": {"use_for_phase3_context": True},
        "evaluation": {"experiment_split": "validation"},
        "retrieval": {"top_k": 10, "embedding_backend": "hashing"},
        "ablation": {"kl_floor": 0.05},
        "inference": {
            "prompt_template": "prompt.txt",
            "prompt_doc_char_limit": 100,
            "include_prompt_in_report": True,
            "mlx_model_name": "base-model",
        },
    }
    example = {
        "example_id": "abc",
        "question": "Question?",
        "answer": "Gold",
        "supporting_fact_titles": [],
        "evidence_documents": [],
    }

    report = runner.build_phase3_report(
        example,
        settings,
        runtime_overrides={
            "retrieval": {"top_k": 3, "embedding_backend": "hashing"},
            "ablation": {"kl_floor": 0.2},
            "inference": {"mlx_model_name": "override-model"},
        },
    )

    assert seen["top_k"] == 3
    assert seen["embedding_backend"] == "hashing"
    assert seen["mlx_model_name"] == "override-model"
    assert report["reasoning_chain"] == ["Step one", "Step two"]
    assert report["runtime_overrides"]["ablation"]["kl_floor"] == 0.2
    assert report["context_transport"] == "mcp"
    assert report["trace_map"]["summary"]["cited_resource_count"] == 1
    assert report["answer_resource_lineage"][0]["tag"] == "R0"
