import pytest

from docagent_kv.evaluation.compare_backends import compare_backends


def make_record(question_id, prediction, anls, prompt_tokens=120):
    return {
        "question_id": question_id,
        "prediction": prediction,
        "anls": anls,
        "prompt_tokens": prompt_tokens,
        "image_tokens": 100,
        "latency_s": 1.0,
    }


def test_compare_backends_finds_the_differences():
    pairs = [
        (make_record("same", "8", 1.0), make_record("same", "8", 1.0)),
        (make_record("answer", "8", 1.0), make_record("answer", "2", 0.0)),
        (make_record("tokens", "8", 1.0), make_record("tokens", "8", 1.0, 90)),
    ]
    result = compare_backends(pairs)
    assert result["different_answers"] == ["answer"]
    assert result["different_tokens"] == ["tokens"]
    assert result["gap"] == pytest.approx(-1 / 3)
