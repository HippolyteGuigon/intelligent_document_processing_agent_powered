"""Compare a run with every page (A) to a run with the answer page only (B)."""

import argparse
import json
import random
import statistics
from pathlib import Path

BUCKETS = ((1, 1), (2, 4), (5, 10), (11, 20))
NUM_RESAMPLES = 2000


def load_trace(path: Path) -> dict[str, dict]:
    """
    The goal of this function is to read the JSONL file of a run

    Arguments:
        -path: Path: The file written by run_baseline
    Returns:
        -records: dict[str, dict]: The records, by question id
    """
    with open(path, encoding="utf-8") as file:
        return {record["question_id"]: record for record in map(json.loads, file)}


def pair_records(
    all_pages: dict[str, dict], oracle: dict[str, dict]
) -> list[tuple[dict, dict]]:
    """
    The goal of this function is to associate the two answers to each question

    Arguments:
        -all_pages: dict[str, dict]: The run with every page
        -oracle: dict[str, dict]: The run with the answer page only
    Returns:
        -pairs: list[tuple[dict, dict]]: The (all pages, oracle) records
    """
    if not all_pages or all_pages.keys() != oracle.keys():
        raise ValueError("Both runs must contain the same questions")
    return [(record, oracle[key]) for key, record in all_pages.items()]


def confidence_interval(values: list[float], seed: int = 0) -> tuple[float, float]:
    """
    The goal of this function is to estimate the 95% confidence interval of a
    mean by bootstrap: the questions are drawn again with replacement

    Arguments:
        -values: list[float]: One value per question
        -seed: int: The seed of the draws
    Returns:
        -bounds: tuple[float, float]: The lower and upper bounds
    """
    generator = random.Random(seed)
    means = sorted(
        statistics.fmean(generator.choices(values, k=len(values)))
        for _ in range(NUM_RESAMPLES)
    )
    return means[int(0.025 * NUM_RESAMPLES)], means[int(0.975 * NUM_RESAMPLES) - 1]


def compare(pairs: list[tuple[dict, dict]]) -> dict:
    """
    The goal of this function is to measure what the search of the page costs
    on a group of questions

    Arguments:
        -pairs: list[tuple[dict, dict]]: The (all pages, oracle) records
    Returns:
        -row: dict: The scores of both runs, the gap with its confidence
        interval, the number of questions that change and the cost
    """

    def mean(side: int, key: str) -> float:
        return statistics.fmean(pair[side][key] for pair in pairs)

    gaps = [oracle["anls"] - all_pages["anls"] for all_pages, oracle in pairs]
    low, high = confidence_interval(gaps)
    return {
        "num_samples": len(pairs),
        "anls_all": mean(0, "anls"),
        "anls_oracle": mean(1, "anls"),
        "gap": statistics.fmean(gaps),
        "gap_low": low,
        "gap_high": high,
        "exact_match_all": mean(0, "exact_match"),
        "exact_match_oracle": mean(1, "exact_match"),
        "better_with_oracle": sum(gap > 0 for gap in gaps),
        "worse_with_oracle": sum(gap < 0 for gap in gaps),
        "latency_all_s": mean(0, "latency_s"),
        "latency_oracle_s": mean(1, "latency_s"),
        "image_tokens_all": mean(0, "image_tokens"),
        "image_tokens_oracle": mean(1, "image_tokens"),
    }


def compare_by_length(pairs: list[tuple[dict, dict]]) -> dict[str, dict]:
    """
    The goal of this function is to compare both runs by number of pages

    Arguments:
        -pairs: list[tuple[dict, dict]]: The (all pages, oracle) records
    Returns:
        -rows: dict[str, dict]: One comparison per non-empty range of pages,
        then "2+" for the multi-page documents and "total"
    """
    groups = {
        str(low) if low == high else f"{low}-{high}": (low, high)
        for low, high in BUCKETS
    }
    groups |= {"2+": (2, BUCKETS[-1][1]), "total": (1, BUCKETS[-1][1])}
    rows = {}
    for label, (low, high) in groups.items():
        group = [pair for pair in pairs if low <= pair[0]["num_pages"] <= high]
        if group:
            rows[label] = compare(group)
    return rows


def format_table(rows: dict[str, dict]) -> str:
    """
    The goal of this function is to format the comparison in Markdown

    Arguments:
        -rows: dict[str, dict]: The result of compare_by_length
    Returns:
        -table: str: The Markdown table
    """
    lines = [
        "| Pages | Questions | ANLS A (all) | ANLS B (oracle) | B - A "
        "| 95% interval | Better / worse with B | Latency A / B (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, row in rows.items():
        lines.append(
            f"| {label} | {row['num_samples']} | {row['anls_all']:.3f} "
            f"| {row['anls_oracle']:.3f} | {row['gap']:+.3f} "
            f"| [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}] "
            f"| {row['better_with_oracle']} / {row['worse_with_oracle']} "
            f"| {row['latency_all_s']:.1f} / {row['latency_oracle_s']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """
    The goal of this function is to compare two traces from the command line
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("all_pages", type=Path, help="Trace of --pages all")
    parser.add_argument("oracle", type=Path, help="Trace of --pages oracle")
    parser.add_argument("--output", type=Path, help="JSON file to write")
    args = parser.parse_args()

    rows = compare_by_length(
        pair_records(load_trace(args.all_pages), load_trace(args.oracle))
    )
    print(format_table(rows))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
