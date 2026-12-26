import json

import pytest
from PIL import Image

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


def make_example(question_id, answers):
    return {
        "questionId": question_id,
        "question": f"Question {question_id}?",
        "question_types": ["layout"],
        "image": Image.new("L", (56, 56)),
        "answers": answers,
    }


def test_evaluate_scores_and_writes_trace(tmp_path):
    model = FakeModel([" San Diego\n", "1975"])
    examples = [make_example("1", ["san diego"]), make_example("2", ["0.28"])]
    trace_path = tmp_path / "traces" / "run.jsonl"

    records = evaluate(model, examples, trace_path)

    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == records
    assert [record["anls"] for record in records] == [1.0, 0.0]
    assert records[0]["prediction"] == "San Diego"
    assert records[0]["image_tokens"] == 100

    prompt, images = model.calls[0]
    assert "Question 1?" in prompt
    assert images[0].mode == "RGB"

    summary = summarize(records)
    assert summary["num_samples"] == 2
    assert summary["anls"] == 0.5
    assert summary["latency_mean_s"] == 0.5


def test_summarize_rejects_empty_run():
    with pytest.raises(ValueError, match="No example"):
        summarize([])
