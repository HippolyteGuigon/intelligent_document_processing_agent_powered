import json

import pytest
from PIL import Image

from docagent_kv.evaluation.examples import Example
from docagent_kv.evaluation.run_baseline import evaluate, summarize
from docagent_kv.model.generation import GenerationResult


class FakeModel:
    """Returns the given answers one after the other, and stores its inputs."""

    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []

    def generate(self, prompt, images):
        self.calls.append((prompt, images))
        return GenerationResult(
            text=next(self.answers),
            prompt_tokens=120,
            image_tokens=100,
            completion_tokens=3,
            latency_s=0.5,
        )


def make_example(question_id, answers, num_images=1):
    return Example(
        question_id=question_id,
        question=f"Question {question_id}?",
        answers=answers,
        question_types=["layout"],
        images=[Image.new("RGB", (56, 56))] * num_images,
        num_pages=3,
        answer_page=2,
    )


def test_evaluate_scores_and_writes_trace(tmp_path):
    model = FakeModel([" San Diego\n", "1975"])
    examples = [make_example("1", ["san diego"], 3), make_example("2", ["0.28"])]
    trace_path = tmp_path / "traces" / "run.jsonl"

    records = evaluate(model, examples, trace_path)

    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == records
    assert [record["anls"] for record in records] == [1.0, 0.0]
    assert records[0]["prediction"] == "San Diego"
    assert records[0]["image_tokens"] == 100

    prompt, images = model.calls[0]
    assert "Question 1?" in prompt
    assert len(images) == 3
    assert (records[0]["num_pages"], records[0]["answer_page"]) == (3, 2)

    summary = summarize(records)
    assert summary["num_samples"] == 2
    assert summary["anls"] == 0.5
    assert summary["latency_mean_s"] == 0.5
    assert summary["ttft_mean_s"] is None
    assert summarize([{**records[0], "ttft_s": 0.2}])["ttft_mean_s"] == 0.2


def test_summarize_rejects_empty_run():
    with pytest.raises(ValueError, match="No example"):
        summarize([])
