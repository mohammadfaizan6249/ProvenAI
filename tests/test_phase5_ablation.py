from pathlib import Path

from provenai.ablation.engine import (
    _execute_ablation_jobs,
    answer_changed,
    classify_resource,
    influence_proxy_score,
)
from provenai.ablation.verify import verify_phase5_outputs


def test_influence_proxy_score_increases_when_answer_changes() -> None:
    score = influence_proxy_score(
        full_answer="They are both American [R0] [R1]",
        ablated_answer="Insufficient evidence.",
        full_citations=["R0", "R1"],
        ablated_citations=[],
    )
    assert score > 0.5


def test_answer_changed_uses_similarity_threshold() -> None:
    assert answer_changed("yes [R0]", "no [R0]", 0.82) is True


def test_classify_resource_keeps_expected_labels() -> None:
    assert classify_resource(True, True) == "Used"
    assert classify_resource(True, False) == "Hallucinated"
    assert classify_resource(False, True) == "Uncited-Influential"
    assert classify_resource(False, False) == "Low-Influence"


def test_verify_phase5_outputs_accepts_valid_report(tmp_path: Path) -> None:
    path = tmp_path / "latest_ablation.json"
    path.write_text(
        (
            '{"example_id":"abc","scoring_method":"influence_proxy","threshold_score":0.2,'
            '"ablation_rows":[{"tag":"R0","title":"Doc","cited":true,"answer_changed":true,'
            '"influence_proxy_score":0.7,"verdict":"Used"}],'
            '"summary":{"documents_tested":1,"verdict_counts":{"Used":1,"Hallucinated":0,'
            '"Uncited-Influential":0,"Low-Influence":0}}}'
        ),
        encoding="utf-8",
    )

    summary = verify_phase5_outputs(path)

    assert summary["example_id"] == "abc"
    assert summary["documents_tested"] == 1


def test_execute_ablation_jobs_preserves_order_and_reports_progress() -> None:
    seen_messages: list[str] = []
    rows = _execute_ablation_jobs(
        documents=[
            {"tag": "R0", "title": "A"},
            {"tag": "R1", "title": "B"},
            {"tag": "R2", "title": "C"},
        ],
        worker_fn=lambda document: {"tag": document["tag"], "title": document["title"]},
        batch_size=2,
        max_workers=2,
        progress_callback=seen_messages.append,
    )

    assert [row["tag"] for row in rows] == ["R0", "R1", "R2"]
    assert seen_messages == [
        "Ablation progress: 2/3 docs processed (batch 1/2, workers=2)",
        "Ablation progress: 3/3 docs processed (batch 2/2, workers=2)",
    ]
