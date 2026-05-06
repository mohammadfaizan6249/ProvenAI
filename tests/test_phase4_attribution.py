from pathlib import Path

from provenai.attribution.citation_audit import (
    audit_report,
    classify_citation_alignment,
    jaccard_similarity,
)
from provenai.attribution.verify import verify_phase4_outputs


def test_classify_citation_alignment_flags_unsupported_tags() -> None:
    result = classify_citation_alignment(["R0", "R9"], ["R0", "R1"])
    assert result["supported_citations"] == ["R0"]
    assert result["unsupported_citations"] == ["R9"]


def test_jaccard_similarity_matches_identical_titles() -> None:
    assert jaccard_similarity("Scott Derrickson", "Scott Derrickson") == 1.0


def test_audit_report_scores_faithful_citations() -> None:
    report = {
        "example_id": "abc",
        "question": "Question?",
        "backend": "mlx",
        "final_answer": "Answer [R1] [R0]",
        "citations": ["R1", "R0"],
        "answer_resource_lineage": [
            {"tag": "R1", "resource_uuid": "uuid-r1", "resource_uri": "hotpotqa://evidence/backend/r1", "trace_tag": "PVR-R1"},
            {"tag": "R0", "resource_uuid": "uuid-r0", "resource_uri": "hotpotqa://evidence/backend/r0", "trace_tag": "PVR-R0"},
        ],
        "trace_map": {"summary": {"cited_resource_count": 2}},
        "supporting_fact_titles": ["Ed Wood", "Scott Derrickson"],
        "retrieved_docs": [
            {"tag": "R0", "title": "Ed Wood", "resource_uuid": "uuid-r0", "resource_uri": "hotpotqa://evidence/backend/r0", "trace_tag": "PVR-R0"},
            {"tag": "R1", "title": "Scott Derrickson", "resource_uuid": "uuid-r1", "resource_uri": "hotpotqa://evidence/backend/r1", "trace_tag": "PVR-R1"},
        ],
    }

    audit = audit_report(report)

    assert audit["verdict"] == "faithful"
    assert audit["metrics"]["exact_f1"] == 1.0
    assert audit["fidelity_score"] == 1.0
    assert audit["fidelity_score_percent"] == 100.0
    assert audit["missed_supporting_titles"] == []
    assert audit["trace_map_summary"]["cited_resource_count"] == 2
    assert audit["mcp_attribution"]["cited_resource_uuids"] == ["uuid-r1", "uuid-r0"]
    assert audit["cited_documents"][0]["resource_uuid"] == "uuid-r1"


def test_audit_report_uses_exact_fidelity_when_configured() -> None:
    report = {
        "example_id": "abc",
        "question": "Question?",
        "backend": "mlx",
        "final_answer": "Answer [R0]",
        "citations": ["R0"],
        "supporting_fact_titles": ["Scott Derrickson"],
        "retrieved_docs": [
            {"tag": "R0", "title": "Scott Derrickson"},
        ],
    }

    audit = audit_report(report, use_semantic_attribution=False)

    assert audit["fidelity_scoring_mode"] == "exact"
    assert audit["metrics"]["fidelity_scoring_mode"] == "exact"
    assert audit["fidelity_score"] == audit["metrics"]["exact_f1"]


def test_verify_phase4_outputs_accepts_valid_audit(tmp_path: Path) -> None:
    path = tmp_path / "latest_audit.json"
    path.write_text(
        (
            '{"example_id":"abc","verdict":"faithful","unsupported_citation_tags":[],'
            '"missed_supporting_titles":[],"metrics":{"exact_precision":1.0,"exact_recall":1.0,'
            '"exact_f1":1.0,"semantic_precision":1.0,"semantic_recall":1.0,"semantic_f1":1.0,'
            '"unsupported_citation_rate":0.0}}'
        ),
        encoding="utf-8",
    )

    summary = verify_phase4_outputs(path)

    assert summary["example_id"] == "abc"
    assert summary["verdict"] == "faithful"
