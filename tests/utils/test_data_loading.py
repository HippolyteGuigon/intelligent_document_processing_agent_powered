import functools

import datasets
import pytest

from docagent_kv.utils import data_loading

EXPECTED_SPLITS = {
    data_loading.load_docvqa: {"validation", "test"},
    data_loading.load_mp_docvqa: {"val", "test"},
    data_loading.load_infographicvqa: {"validation", "test"},
    data_loading.load_funsd: {"train", "test"},
    data_loading.load_cord: {"train", "validation", "test"},
}


@pytest.fixture(autouse=True)
def streaming(monkeypatch):
    """
    The goal of this fixture is to stream the datasets from the Hub
    instead of downloading them entirely

    Arguments:
        -monkeypatch: pytest.MonkeyPatch: The pytest tool used to
        temporarily replace load_dataset
    Returns:
        -None
    """
    monkeypatch.setattr(
        data_loading,
        "load_dataset",
        functools.partial(datasets.load_dataset, streaming=True),
    )


@pytest.mark.parametrize(
    ("loader", "splits"),
    EXPECTED_SPLITS.items(),
    ids=[loader.__name__ for loader in EXPECTED_SPLITS],
)
def test_loader_retrieves_data(loader, splits):
    """
    The goal of this function is to check that a data loading function
    retrieves every expected split and that each split contains data

    Arguments:
        -loader: Callable: The data loading function to test
        -splits: set[str]: The names of the splits expected
        in the dataset
    Returns:
        -None
    """
    dataset = loader()

    assert set(dataset) == splits
    for split in splits:
        assert next(iter(dataset[split]))
