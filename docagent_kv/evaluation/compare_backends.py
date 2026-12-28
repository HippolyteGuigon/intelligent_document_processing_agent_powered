"""Check that two backends give equivalent answers to the same questions."""

import argparse
import statistics
from pathlib import Path

from docagent_kv.evaluation.compare_pages import (
    confidence_interval,
    load_trace,
    pair_records,
)


def compare_backends(pairs: list[tuple[dict, dict]]) -> dict:
    """
    The goal of this function is to compare the inputs, the answers and the
    scores of two backends

    Arguments:
        -pairs: list[tuple[dict, dict]]: The (reference, candidate) records
    Returns:
        -result: dict: The scores, the gap with its 95% confidence interval, and
        the ids of the questions whose inputs or answers differ
    """

    def differing(*keys: str) -> list[str]:
        return [
            reference["question_id"]
            for reference, candidate in pairs
            if any(reference[key] != candidate[key] for key in keys)
        ]

    def mean(side: int, key: str) -> float:
        return statistics.fmean(pair[side][key] for pair in pairs)

    gaps = [candidate["anls"] - reference["anls"] for reference, candidate in pairs]
    return {
        "num_samples": len(pairs),
        "anls": (mean(0, "anls"), mean(1, "anls")),
        "gap": statistics.fmean(gaps),
        "gap_interval": confidence_interval(gaps),
        "latency_s": (mean(0, "latency_s"), mean(1, "latency_s")),
        "different_tokens": differing("prompt_tokens", "image_tokens"),
        "different_answers": differing("prediction"),
    }


def main() -> None:
    """
    The goal of this function is to compare two traces from the command line
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Trace of transformers")
    parser.add_argument("candidate", type=Path, help="Trace of vLLM")
    args = parser.parse_args()

    pairs = pair_records(load_trace(args.reference), load_trace(args.candidate))
    result = compare_backends(pairs)
    total, tokens = result["num_samples"], result["different_tokens"]
    low, high = result["gap_interval"]
    print(f"Questions          {total}")
    print(f"Same token counts  {total - len(tokens)} / {total}")
    print(f"Same answers       {total - len(result['different_answers'])} / {total}")
    print("ANLS               {:.4f} -> {:.4f}".format(*result["anls"]))
    print(f"Gap                {result['gap']:+.4f} [{low:+.4f}, {high:+.4f}]")
    print("Latency (s)        {:.2f} -> {:.2f}".format(*result["latency_s"]))

    if tokens:
        print(f"\nThe inputs differ, first questions: {tokens[:5]}")
        print("Fix this first: the scores are not comparable")
    for reference, candidate in pairs:
        if reference["question_id"] in result["different_answers"]:
            print(
                f"\n{reference['question_id']}: {reference['question']}"
                f"\n  reference {reference['prediction']!r}"
                f"\n  candidate {candidate['prediction']!r}"
            )


if __name__ == "__main__":
    main()
