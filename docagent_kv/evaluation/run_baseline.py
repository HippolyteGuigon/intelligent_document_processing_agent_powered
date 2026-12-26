"""Evaluate the non-agentic baseline: a single VLM call per DocVQA question."""

import argparse
import json
import statistics
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Protocol

from PIL import Image

from docagent_kv.evaluation.metrics import anls, exact_match
from docagent_kv.model.generation import GenerationResult
from docagent_kv.utils.data_loading import load_docvqa

PROMPT_TEMPLATE = (
    "{question}\n"
    "Answer with the shortest text span from the document that answers the "
    "question, copied exactly as written. Do not write a full sentence."
)


class Model(Protocol):
    """
    The goal of this class is to describe what the evaluation expects from a
    model, so that any backend can be evaluated with the same code
    """

    def generate(self, prompt: str, images: list[Image.Image]) -> GenerationResult: ...


def evaluate(model: Model, examples: Iterable[dict], trace_path: Path) -> list[dict]:
    """
    The goal of this function is to answer and score every example, and to
    write one JSON line per example as soon as it is processed, so that an
    interrupted run keeps its results

    Arguments:
        -model: Model: The model to evaluate
        -examples: Iterable[dict]: The DocVQA examples
        -trace_path: Path: The JSONL file to write
    Returns:
        -records: list[dict]: The content of the JSONL file
    """
    records = []
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as file:
        for index, example in enumerate(examples, start=1):
            result = model.generate(
                PROMPT_TEMPLATE.format(question=example["question"]),
                [example["image"].convert("RGB")],
            )
            generation = asdict(result)
            prediction = generation.pop("text").strip()
            record = {
                "question_id": example["questionId"],
                "question_types": example["question_types"],
                "question": example["question"],
                "prediction": prediction,
                "answers": example["answers"],
                "anls": anls(prediction, example["answers"]),
                "exact_match": exact_match(prediction, example["answers"]),
                **generation,
            }
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"[{index}] anls={record['anls']:.2f} {prediction!r}", flush=True)
    return records


def summarize(records: list[dict]) -> dict:
    """
    The goal of this function is to aggregate the records of a run

    Arguments:
        -records: list[dict]: The records returned by evaluate
    Returns:
        -summary: dict: The mean scores, latency and token counts
    """
    if not records:
        raise ValueError("No example was evaluated")

    def mean(key: str) -> float:
        return statistics.fmean(record[key] for record in records)

    return {
        "num_samples": len(records),
        "anls": mean("anls"),
        "exact_match": mean("exact_match"),
        "latency_mean_s": mean("latency_s"),
        "latency_median_s": statistics.median(r["latency_s"] for r in records),
        "prompt_tokens_mean": mean("prompt_tokens"),
        "image_tokens_mean": mean("image_tokens"),
        "completion_tokens_mean": mean("completion_tokens"),
    }


def main() -> None:
    """
    The goal of this function is to run the baseline from the command line
    """
    # Imported here to keep the evaluation code usable without loading torch
    from docagent_kv.model.qwen_vl import CONFIG_PATH, QwenVL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default=CONFIG_PATH)
    parser.add_argument(
        "--num-samples", type=int, default=50, help="0 for the full split"
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument("--output-dir", type=Path, default=Path("traces"))
    args = parser.parse_args()

    # The test split has no public answers, only validation can be scored
    dataset = load_docvqa(split="validation")
    if args.num_samples > 0:
        # Consecutive questions share the same page, hence the shuffle
        dataset = dataset.shuffle(seed=args.seed)
        dataset = dataset.select(range(min(args.num_samples, len(dataset))))

    model = QwenVL(args.model_config)
    run_name = f"baseline_docvqa_{datetime.now():%Y%m%d_%H%M%S}"
    trace_path = args.output_dir / f"{run_name}.jsonl"
    summary = {
        "model_config": model.config,
        "device": model.device,
        "prompt_template": PROMPT_TEMPLATE,
        "seed": args.seed,
        **summarize(evaluate(model, dataset, trace_path)),
    }
    summary_path = args.output_dir / f"{run_name}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nANLS         {summary['anls']:.4f}")
    print(f"Exact match  {summary['exact_match']:.4f}")
    print(f"Latency      {summary['latency_mean_s']:.2f} s per question (mean)")
    print(f"Image tokens {summary['image_tokens_mean']:.0f} per question (mean)")
    print(f"Trace        {trace_path}")


if __name__ == "__main__":
    main()
