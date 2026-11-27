from unittest.mock import MagicMock

import pytest

from docagent_kv.utils import data_loading

EXPECTED_REPOS = {
    data_loading.load_docvqa: "lmms-lab-encoder/DocVQA",
    data_loading.load_mp_docvqa: "lmms-lab-encoder/MP-DocVQA",
    data_loading.load_infographicvqa: "lmms-lab-encoder/DocVQA",
    data_loading.load_funsd: "nielsr/funsd",
    data_loading.load_cord: "naver-clova-ix/cord-v2",
}


@pytest.mark.parametrize(
    ("loader", "repo"),
    EXPECTED_REPOS.items(),
    ids=[loader.__name__ for loader in EXPECTED_REPOS],
)
def test_loader_calls_expected_repo(monkeypatch, loader, repo):
    """
    The goal of this function is to check, without any network access,
    that a data loading function requests the expected Hub dataset

    Arguments:
        -monkeypatch: pytest.MonkeyPatch: The pytest tool used to
        replace load_dataset by a mock
        -loader: Callable: The data loading function to test
        -repo: str: The name of the expected Hub dataset
    Returns:
        -None
    """
    mock_load_dataset = MagicMock()
    monkeypatch.setattr(data_loading, "load_dataset", mock_load_dataset)

    dataset = loader()

    mock_load_dataset.assert_called_once()
    assert mock_load_dataset.call_args.args[0] == repo
    assert dataset is mock_load_dataset.return_value
