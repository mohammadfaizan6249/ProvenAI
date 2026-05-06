from provenai.apps.streamlit_app import (
    _build_example_option_label,
    _build_audit_metric_rows,
    _build_metric_card_html,
    _select_dashboard_examples,
    _build_trace_lineage_rows,
    _build_trace_map_summary_card_html,
    _build_influence_row_html,
    _render_text_with_citation_pills,
    _select_retrieved_docs_by_tag,
    _summarize_verdict_counts,
)
from provenai.models.llm import _improve_citation_completeness


def test_improve_citation_completeness_adds_missing_supporting_tag() -> None:
    result = {
        "final_answer": "The park opened on 15 August 1843 [R0].",
        "citations": ["R0"],
        "evidence_summary": "Tivoli Gardens opened on 15 August 1843 and Tivolis Koncertsal is located there.",
    }
    retrieved_docs = [
        {"tag": "R0", "title": "Tivoli Gardens"},
        {"tag": "R1", "title": "Tivolis Koncertsal"},
    ]
    gold_example = {"supporting_fact_titles": ["Tivoli Gardens", "Tivolis Koncertsal"]}

    improved = _improve_citation_completeness(
        result=result,
        retrieved_docs=retrieved_docs,
        gold_example=gold_example,
        max_citations=2,
    )

    assert improved["citations"] == ["R0", "R1"]


def test_render_text_with_citation_pills_builds_anchor_markup() -> None:
    rendered = _render_text_with_citation_pills("Answer [R0] then [R1].")

    assert "href='#source-r0'" in rendered
    assert "href='#source-r1'" in rendered
    assert "Answer " in rendered


def test_build_metric_card_html_includes_explicit_label_and_value() -> None:
    html_output = _build_metric_card_html("Fidelity Score", "50.00%")

    assert "Fidelity Score" in html_output
    assert "50.00%" in html_output
    assert "provenai-metric-label" in html_output


def test_build_audit_metric_rows_stringifies_mixed_metric_types() -> None:
    rows = _build_audit_metric_rows(
        {
            "semantic_f1": 0.5,
            "fidelity_scoring_mode": "semantic",
            "unsupported_citation_rate": 0.0,
        }
    )

    assert rows == [
        {"metric": "Semantic F1", "value": "0.5000"},
        {"metric": "Fidelity Scoring Mode", "value": "semantic"},
        {"metric": "Unsupported Citation Rate", "value": "0.0000"},
    ]


def test_select_retrieved_docs_by_tag_preserves_citation_order() -> None:
    docs = _select_retrieved_docs_by_tag(
        [
            {"tag": "R0", "title": "First"},
            {"tag": "R1", "title": "Second"},
        ],
        ["R1", "R0"],
    )

    assert [doc["title"] for doc in docs] == ["Second", "First"]


def test_summarize_verdict_counts_returns_readable_headline() -> None:
    summary = _summarize_verdict_counts(
        {
            "Used": 1,
            "Hallucinated": 2,
            "Uncited-Influential": 0,
            "Low-Influence": 3,
        }
    )

    assert summary == "1 genuinely used, 2 hallucinated, 3 low-influence"


def test_build_influence_row_html_contains_verdict_color_class() -> None:
    html_output = _build_influence_row_html(
        {
            "tag": "R0",
            "title": "Doc",
            "verdict": "Uncited-Influential",
            "influence_proxy_score": 0.72,
            "cited": False,
            "answer_changed": True,
        },
        threshold_score=0.4,
    )

    assert "fill-uncited-influential" in html_output
    assert "threshold=0.4000" in html_output


def test_build_trace_lineage_rows_stringifies_lineage_entries() -> None:
    rows = _build_trace_lineage_rows(
        [
            {
                "tag": "R0",
                "title": "Scott Derrickson",
                "resource_uuid": "uuid-r0",
                "resource_uri": "hotpotqa://evidence/backend/r0",
                "trace_tag": "PVR-R0",
                "relation": "grounds_answer",
                "related_resources": [{"resource_uuid": "uuid-example-1"}],
                "resolved": True,
            }
        ]
    )

    assert rows == [
        {
            "tag": "R0",
            "title": "Scott Derrickson",
            "resource_uuid": "uuid-r0",
            "resource_uri": "hotpotqa://evidence/backend/r0",
            "trace_tag": "PVR-R0",
            "relation": "grounds_answer",
            "related_resources": "1",
            "resolved": "true",
        }
    ]


def test_build_trace_map_summary_card_html_shows_key_counts() -> None:
    html_output = _build_trace_map_summary_card_html(
        {
            "summary": {
                "cited_resource_count": 2,
                "retrieved_resource_count": 5,
                "related_resource_count": 3,
                "unresolved_citation_count": 1,
                "reasoning_only_citation_count": 0,
            }
        }
    )

    assert "2 cited resources" in html_output
    assert "5 retrieved resources" in html_output
    assert "unresolved citations=1" in html_output


def test_select_dashboard_examples_prefers_curated_featured_examples() -> None:
    examples = [
        {"example_id": "5ae26197554299495565da51", "question": "Taylor Swift question"},
        {"example_id": "other", "question": "Random question"},
        {"example_id": "5a82c51055429966c78a6a8d", "question": "Michael Jackson question"},
    ]

    featured = _select_dashboard_examples(examples, source="dev_small", collection="featured")
    all_examples = _select_dashboard_examples(examples, source="dev_small", collection="all")

    assert [example["example_id"] for example in featured] == [
        "5ae26197554299495565da51",
        "5a82c51055429966c78a6a8d",
    ]
    assert [example["example_id"] for example in all_examples[:2]] == [
        "5ae26197554299495565da51",
        "5a82c51055429966c78a6a8d",
    ]


def test_build_example_option_label_marks_featured_examples() -> None:
    label = _build_example_option_label(
        {"example_id": "abc", "question": "Who is Taylor Swift?"},
        index=0,
        featured=True,
    )

    assert label.startswith("0: [Featured]")
