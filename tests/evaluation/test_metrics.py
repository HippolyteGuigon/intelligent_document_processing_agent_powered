import pytest

from docagent_kv.evaluation.metrics import anls, exact_match, levenshtein


@pytest.mark.parametrize(
    ("first", "second", "distance"),
    [("", "", 0), ("", "abc", 3), ("kitten", "sitting", 3), ("abc", "abc", 0)],
)
def test_levenshtein(first, second, distance):
    assert levenshtein(first, second) == distance
    assert levenshtein(second, first) == distance


@pytest.mark.parametrize(
    ("prediction", "answers", "score"),
    [
        ("0.28", ["0.28"], 1.0),
        ("  ITC   Limited ", ["itc limited"], 1.0),
        # One wrong character out of four
        ("0.23", ["0.28"], 0.75),
        # The best reference is kept, whatever its position
        ("San Diego", ["california", "san diego"], 1.0),
        # A normalized distance equal to the threshold already gives 0
        ("ab", ["ac"], 0.0),
        ("paris", ["london"], 0.0),
        ("", ["0.28"], 0.0),
    ],
)
def test_anls(prediction, answers, score):
    assert anls(prediction, answers) == pytest.approx(score)


def test_exact_match():
    assert exact_match(" San  Diego", ["california", "san diego"]) == 1.0
    assert exact_match("San Diego.", ["san diego"]) == 0.0


@pytest.mark.parametrize("metric", [anls, exact_match])
def test_metrics_reject_missing_answers(metric):
    with pytest.raises(ValueError, match="reference answer"):
        metric("0.28", [])
