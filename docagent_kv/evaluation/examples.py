"""Common format of the evaluated questions, whatever the source dataset."""

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from datasets import Dataset
from PIL import Image

from docagent_kv.utils.data_loading import (
    load_docvqa,
    load_infographicvqa,
    load_mp_docvqa,
)

PAGE_MODES = ("all", "oracle")


@dataclass(frozen=True)
class Example:
    """
    The goal of this class is to describe one question to evaluate

    Arguments:
        -question_id: str: The id of the question in its dataset
        -question: str: The question
        -answers: list[str]: The accepted answers
        -question_types: list[str]: The categories given by the dataset, if any
        -images: list[Image.Image]: The pages sent to the model
        -num_pages: int: The number of pages of the document, which is larger
        than the number of images when only the answer page is sent
        -answer_page: int: The index of the answer page, starting at 0
    """

    question_id: str
    question: str
    answers: list[str]
    question_types: list[str]
    images: list[Image.Image]
    num_pages: int
    answer_page: int


def parse_text_list(text: str) -> list[str]:
    """
    The goal of this function is to read a list that MP-DocVQA stores as text,
    e.g. "['ITC Limited', 'itc limited']"

    Arguments:
        -text: str: The Python representation of the list
    Returns:
        -values: list[str]: The list
    """
    values = ast.literal_eval(text)
    if not isinstance(values, list):
        raise ValueError(f"Expected a list, got {text!r}")
    return [str(value) for value in values]


def from_docvqa(row: dict, pages: str) -> Example:
    """
    The goal of this function is to convert a DocVQA question. The document
    has a single page, so both page modes are equivalent
    """
    return Example(
        question_id=row["questionId"],
        question=row["question"],
        answers=row["answers"],
        question_types=row["question_types"],
        images=[row["image"].convert("RGB")],
        num_pages=1,
        answer_page=0,
    )


def from_infographicvqa(row: dict, pages: str) -> Example:
    """
    The goal of this function is to convert an InfographicVQA question. The
    document is a single image, so both page modes are equivalent
    """
    return from_docvqa({**row, "question_types": row["answer_type"]}, pages)


def from_mp_docvqa(row: dict, pages: str) -> Example:
    """
    The goal of this function is to convert an MP-DocVQA question, with every
    page of the document ("all") or only the page of the answer ("oracle")
    """
    num_pages = len(parse_text_list(row["page_ids"]))
    answer_page = int(row["answer_page_idx"])
    if not 0 <= answer_page < num_pages:
        raise ValueError(
            f"Question {row['questionId']}: page {answer_page} out of {num_pages}"
        )
    kept = [answer_page] if pages == "oracle" else range(num_pages)
    return Example(
        question_id=row["questionId"],
        question=row["question"],
        answers=parse_text_list(row["answers"]),
        question_types=[],
        # The columns are numbered from 1, the answer page from 0
        images=[row[f"image_{index + 1}"].convert("RGB") for index in kept],
        num_pages=num_pages,
        answer_page=answer_page,
    )


@dataclass(frozen=True)
class DatasetSpec:
    """
    The goal of this class is to describe how to load and convert a dataset

    Arguments:
        -load: Callable: The function that downloads a split
        -split: str: The split with public answers, the only one to be scored
        -convert: Callable: The function that turns a row into an Example
    """

    load: Callable[..., Dataset]
    split: str
    convert: Callable[[dict, str], Example]


DATASETS = {
    "docvqa": DatasetSpec(load_docvqa, "validation", from_docvqa),
    "mp_docvqa": DatasetSpec(load_mp_docvqa, "val", from_mp_docvqa),
    "infographicvqa": DatasetSpec(
        load_infographicvqa, "validation", from_infographicvqa
    ),
}


def load_examples(
    name: str,
    pages: str = "all",
    num_samples: int = 0,
    seed: int = 0,
    max_pages: int = 0,
) -> Iterator[Example]:
    """
    The goal of this function is to draw the questions to evaluate. The draw
    does not depend on the page mode, so that two runs with the same other
    arguments can be compared question by question

    Arguments:
        -name: str: A key of DATASETS
        -pages: str: "all" to send the whole document, "oracle" to send only
        the page of the answer
        -num_samples: int: The number of questions, 0 for the full split
        -seed: int: The sampling seed
        -max_pages: int: Skip the longer documents, 0 for no limit
    Returns:
        -examples: Iterator[Example]: The questions, whose images are decoded
        one question at a time
    """
    if pages not in PAGE_MODES:
        raise ValueError(f"Unknown page mode {pages!r}, expected {PAGE_MODES}")
    spec = DATASETS[name]
    dataset = spec.load(split=spec.split)
    if max_pages > 0 and "page_ids" in dataset.column_names:
        # Reading a single column avoids decoding the images
        lengths = [len(parse_text_list(ids)) for ids in dataset["page_ids"]]
        dataset = dataset.select(
            [index for index, length in enumerate(lengths) if length <= max_pages]
        )
    if num_samples > 0:
        # Consecutive questions share the same document, hence the shuffle
        dataset = dataset.shuffle(seed=seed)
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    return (spec.convert(row, pages) for row in dataset)
