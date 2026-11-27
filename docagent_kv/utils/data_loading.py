"""Download the public document datasets from the Hugging Face Hub."""

from datasets import Dataset, DatasetDict, load_dataset


def load_docvqa(split: str | None = None) -> Dataset | DatasetDict:
    """
    The goal of this function is to retrieve the DocVQA dataset
    (questions on single-page documents)

    Arguments:
        -split: str | None: The split to load ("validation" or "test"),
        None to load all splits
    Returns:
        -dataset: Dataset | DatasetDict: The raw DocVQA dataset
    """
    return load_dataset("lmms-lab-encoder/DocVQA", "DocVQA", split=split)


def load_mp_docvqa(split: str | None = None) -> Dataset | DatasetDict:
    """
    The goal of this function is to retrieve the MP-DocVQA dataset
    (questions on documents of up to 20 pages)

    Arguments:
        -split: str | None: The split to
        load ("val" or "test"),
        None to load all splits
    Returns:
        -dataset: Dataset | DatasetDict: The
        raw MP-DocVQA dataset
    """
    return load_dataset("lmms-lab-encoder/MP-DocVQA", split=split)


def load_infographicvqa(split: str | None = None) -> Dataset | DatasetDict:
    """
    The goal of this function is to retrieve the InfographicVQA dataset
    (questions on infographics)

    Arguments:
        -split: str | None: The split to
        load ("validation" or "test"),
        None to load all splits
    Returns:
        -dataset: Dataset | DatasetDict: The
        raw InfographicVQA dataset
    """
    return load_dataset("lmms-lab-encoder/DocVQA", "InfographicVQA", split=split)


def load_funsd(split: str | None = None) -> Dataset | DatasetDict:
    """
    The goal of this function is to retrieve the FUNSD dataset
    (forms annotated with questions and answers)

    Arguments:
        -split: str | None: The split to
        load ("train" or "test"),
        None to load all splits
    Returns:
        -dataset: Dataset | DatasetDict: The
        raw FUNSD dataset
    """
    return load_dataset("nielsr/funsd", split=split)


def load_cord(split: str | None = None) -> Dataset | DatasetDict:
    """
    The goal of this function is to retrieve the CORD dataset
    (receipts annotated with items and totals)

    Arguments:
        -split: str | None: The split to load ("train", "validation" or "test"),
        None to load all splits
    Returns:
        -dataset: Dataset | DatasetDict: The
        raw CORD dataset
    """
    return load_dataset("naver-clova-ix/cord-v2", split=split)
