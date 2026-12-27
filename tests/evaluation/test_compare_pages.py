import json

import pytest

from docagent_kv.evaluation import compare_pages


def make_record(question_id, num_pages, anls):
    return {
        "question_id": question_id,
        "num_pages": num_pages,
        "anls": anls,
        "exact_match": float(anls == 1.0),
        "latency_s": float(num_pages),
        "image_tokens": 100 * num_pages,
    }


def make_run(scores):
    return {key: make_record(key, *value) for key, value in scores.items()}


def test_compare_by_length():
    all_pages = make_run({"a": (1, 1.0), "b": (3, 0.0), "c": (4, 1.0), "d": (20, 0.5)})
    oracle = make_run({"a": (1, 1.0), "b": (3, 1.0), "c": (4, 0.8), "d": (20, 1.0)})

    rows = compare_pages.compare_by_length(
        compare_pages.pair_records(all_pages, oracle)
    )

    # No document between 5 and 10 pages, hence no row
    assert list(rows) == ["1", "2-4", "11-20", "2+", "total"]
    assert rows["1"]["gap"] == 0
    assert rows["2-4"]["gap"] == pytest.approx(0.4)
    assert rows["2-4"]["better_with_oracle"] == 1
    assert rows["2-4"]["worse_with_oracle"] == 1
    assert rows["2+"]["num_samples"] == 3
    assert rows["total"]["gap_low"] <= rows["total"]["gap"] <= rows["total"]["gap_high"]
    assert "| 11-20 | 1 | 0.500 | 1.000 | +0.500 |" in compare_pages.format_table(rows)


def test_pair_records_rejects_different_questions():
    with pytest.raises(ValueError, match="same questions"):
        compare_pages.pair_records(make_run({"a": (1, 1.0)}), make_run({"b": (1, 1.0)}))


def test_load_trace(tmp_path):
    path = tmp_path / "run.jsonl"
    record = make_record("a", 2, 1.0)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    assert compare_pages.load_trace(path) == {"a": record}


def test_confidence_interval_of_constant_values():
    assert compare_pages.confidence_interval([0.5] * 10) == (0.5, 0.5)
