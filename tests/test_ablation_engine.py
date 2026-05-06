from provenai.ablation.engine import classify_resource


def test_classify_resource_labels() -> None:
    assert classify_resource(True, True) == "Used"
    assert classify_resource(True, False) == "Hallucinated"
    assert classify_resource(False, True) == "Uncited-Influential"
    assert classify_resource(False, False) == "Low-Influence"

