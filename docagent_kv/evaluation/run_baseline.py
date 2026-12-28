"""Evaluate the non-agentic baseline: a single VLM call per question."""

import argparse
import json
import statistics
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Protocol

from PIL import Image

from docagent_kv.evaluation.examples import (
    DATASETS,
    PAGE_MODES,
    Example,
    load_examples,
)
from docagent_kv.evaluation.metrics import anls, exact_match
from docagent_kv.model.generation import GenerationResult

BACKENDS = ("transformers", "vllm")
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

    config: dict
    device: str

    def generate(self, prompt: str, images: list[Image.Image]) -> GenerationResult: ...


def evaluate(model: Model, examples: Iterable[Example], trace_path: Path) -> list[dict]:
    """
    The goal of this function is to answer and score every example, and to
    write one JSON line per example as soon as it is processed, so that an
    interrupted run keeps its results

    Arguments:
        -model: Model: The model to evaluate
        -examples: Iterable[Example]: The questions to answer
        -trace_path: Path: The JSONL file to write
    Returns:
        -records: list[dict]: The content of the JSONL file
    """
    records = []
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as file:
        for index, example in enumerate(examples, start=1):
            result = model.generate(
                PROMPT_TEMPLATE.format(question=example.question),
                example.images,
            )
            generation = asdict(result)
            prediction = generation.pop("text").strip()
            record = {
                "question_id": example.question_id,
                "question_types": example.question_types,
                "question": example.question,
                "num_pages": example.num_pages,
                "answer_page": example.answer_page,
                "prediction": prediction,
                "answers": example.answers,
                "anls": anls(prediction, example.answers),
                "exact_match": exact_match(prediction, example.answers),
                **generation,
            }
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(
                f"[{index}] pages={example.num_pages} "
                f"anls={record['anls']:.2f} {prediction!r}",
                flush=True,
            )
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

    ttfts = [r["ttft_s"] for r in records if r.get("ttft_s") is not None]
    return {
        "num_samples": len(records),
        "anls": mean("anls"),
        "exact_match": mean("exact_match"),
        "latency_mean_s": mean("latency_s"),
        "latency_median_s": statistics.median(r["latency_s"] for r in records),
        "ttft_mean_s": statistics.fmean(ttfts) if ttfts else None,
        "prompt_tokens_mean": mean("prompt_tokens"),
        "image_tokens_mean": mean("image_tokens"),
        "completion_tokens_mean": mean("completion_tokens"),
    }


def load_model(backend: str, config_path: str) -> Model:
    """
    The goal of this function is to create the model to evaluate

    Arguments:
        -backend: str: "transformers" to load the weights in this process,
        "vllm" to query a server that is already started
        -config_path: str: The path of the YAML config file
    Returns:
        -model: Model: The model
    """
    # Imported here so that the vLLM backend does not load torch
    if backend == "vllm":
        from docagent_kv.model.vllm_client import VLLMClient

        return VLLMClient(config_path)

    from docagent_kv.model.qwen_vl import QwenVL

    return QwenVL(config_path)


def main() -> None:
    """
    The goal of this function is to run the baseline from the command line
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default="configs/qwen_vl.yaml")
    parser.add_argument("--backend", choices=BACKENDS, default="transformers")
    parser.add_argument("--dataset", choices=DATASETS, default="docvqa")
    parser.add_argument(
        "--pages",
        choices=PAGE_MODES,
        default="all",
        help="all: the whole document, oracle: only the page of the answer",
    )
    parser.add_argument(
        "--max-pages", type=int, default=0, help="Skip longer documents, 0 for all"
    )
    parser.add_argument(
        "--num-samples", type=int, default=50, help="0 for the full split"
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument("--output-dir", type=Path, default=Path("traces"))
    args = parser.parse_args()

    examples = load_examples(
        args.dataset, args.pages, args.num_samples, args.seed, args.max_pages
    )
    model = load_model(args.backend, args.model_config)
    # The transformers runs keep their original name
    prefix = (
        "baseline" if args.backend == "transformers" else f"baseline_{args.backend}"
    )
    run_name = f"{prefix}_{args.dataset}_{args.pages}_{datetime.now():%Y%m%d_%H%M%S}"
    trace_path = args.output_dir / f"{run_name}.jsonl"
    summary = {
        "model_config": model.config,
        "backend": args.backend,
        "device": model.device,
        "prompt_template": PROMPT_TEMPLATE,
        "dataset": args.dataset,
        "pages": args.pages,
        "max_pages": args.max_pages,
        "seed": args.seed,
        **summarize(evaluate(model, examples, trace_path)),
    }
    summary_path = args.output_dir / f"{run_name}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nANLS         {summary['anls']:.4f}")
    print(f"Exact match  {summary['exact_match']:.4f}")
    print(f"Latency      {summary['latency_mean_s']:.2f} s per question (mean)")
    if summary["ttft_mean_s"] is not None:
        print(f"First token  {summary['ttft_mean_s']:.2f} s per question (mean)")
    print(f"Image tokens {summary['image_tokens_mean']:.0f} per question (mean)")
    print(f"Trace        {trace_path}")


if __name__ == "__main__":
    main()
