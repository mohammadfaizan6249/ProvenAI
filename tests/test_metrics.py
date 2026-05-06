from provenai.evaluation.runner import aggregate_results
from provenai.evaluation.metrics import accuracy


def test_accuracy_handles_zero_total() -> None:
    assert accuracy(0, 0) == 0.0


def test_accuracy_returns_fraction() -> None:
    assert accuracy(8, 10) == 0.8


def test_aggregate_results_includes_mean_fidelity_score() -> None:
    aggregate = aggregate_results(
        [
            {
                "answer_correct": True,
                "phase4": {"fidelity_score": 0.8, "metrics": {"exact_f1": 0.7, "semantic_f1": 0.8}},
                "phase5": None,
            },
            {
                "answer_correct": False,
                "phase4": {"fidelity_score": 0.6, "metrics": {"exact_f1": 0.5, "semantic_f1": 0.6}},
                "phase5": None,
            },
        ]
    )

    assert aggregate["mean_fidelity_score"] == 0.7
