from provenai.evaluation.runner import answer_is_correct


def test_answer_is_correct_accepts_gold_substring_in_full_sentence() -> None:
    assert answer_is_correct(
        "flotilla",
        "Vice-Admiral Iqbal Fazl Quadir was on a flotilla when he participated in the attack. [R1]",
    )


def test_answer_is_correct_accepts_date_substring_in_sentence() -> None:
    assert answer_is_correct(
        "15 August 1843",
        "The park opened on 15 August 1843 [R0].",
    )
