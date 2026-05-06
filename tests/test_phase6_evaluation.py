from pathlib import Path

from provenai.evaluation.runner import aggregate_results, answer_is_correct, load_experiment_examples
from provenai.evaluation.verify import verify_phase6_outputs
from provenai.retrieval.corpus import write_jsonl


def test_answer_is_correct_handles_yes_no_labels() -> None:
    assert answer_is_correct("yes", "Yes [R0].") is True
    assert answer_is_correct("no", "yes [R0].") is False


def test_answer_is_correct_handles_semantic_yes_no_phrases() -> None:
    assert answer_is_correct("yes", "They are of the same nationality [R0] [R1].") is True
    assert answer_is_correct("no", "They are not located in the same neighborhood [R0] [R1].") is True


def test_aggregate_results_summarizes_examples() -> None:
    example_results = [
        {
            "answer_correct": True,
            "phase4": {"fidelity_score": 1.0, "metrics": {"exact_f1": 1.0, "semantic_f1": 1.0}},
            "phase5": {"summary": {"mean_influence_proxy_score": 0.4, "verdict_counts": {"Used": 2}}},
        },
        {
            "answer_correct": False,
            "phase4": {"fidelity_score": 0.5, "metrics": {"exact_f1": 0.5, "semantic_f1": 0.5}},
            "phase5": {"summary": {"mean_influence_proxy_score": 0.2, "verdict_counts": {"Low-Influence": 3}}},
        },
    ]

    aggregate = aggregate_results(example_results)

    assert aggregate["examples"] == 2
    assert aggregate["answer_accuracy"] == 0.5
    assert aggregate["mean_fidelity_score"] == 0.75
    assert aggregate["mean_exact_f1"] == 0.75


def test_verify_phase6_outputs_accepts_valid_report(tmp_path: Path) -> None:
    path = tmp_path / "latest_evaluation.json"
    path.write_text(
        (
            '{"aggregate":{"examples":2,"answer_accuracy":0.5,"mean_fidelity_score":0.75,"mean_exact_f1":0.7,'
            '"mean_semantic_f1":0.8,"mean_influence_proxy_score":0.3,"verdict_counts":{"Used":2}},'
            '"examples":[{"example_id":"a"},{"example_id":"b"}]}'
        ),
        encoding="utf-8",
    )

    summary = verify_phase6_outputs(path)

    assert summary["examples"] == 2
    assert summary["mean_fidelity_score"] == 0.75
    assert summary["mean_semantic_f1"] == 0.8


def test_load_experiment_examples_uses_full_split_when_limit_is_zero(tmp_path: Path) -> None:
    processed_dir = tmp_path
    rows = [
        {"example_id": "a", "question": "Q1"},
        {"example_id": "b", "question": "Q2"},
        {"example_id": "c", "question": "Q3"},
    ]
    write_jsonl(processed_dir / "hotpotqa_distractor_validation_examples.jsonl", rows)

    examples = load_experiment_examples(
        {
            "paths": {"processed_data_dir": str(processed_dir)},
            "project": {"dataset_variant": "distractor"},
            "evaluation": {
                "experiment_source": "split",
                "experiment_split": "validation",
                "experiment_limit": 0,
            },
        }
    )

    assert [row["example_id"] for row in examples] == ["a", "b", "c"]
