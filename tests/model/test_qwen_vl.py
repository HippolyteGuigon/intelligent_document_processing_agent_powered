from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from docagent_kv.model import qwen_vl

IMAGE_TOKEN_ID = 9


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_get_device_auto(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert qwen_vl.get_device() == expected


def test_get_device_explicit():
    assert qwen_vl.get_device("cpu") == "cpu"


def test_generate_counts_tokens():
    """
    The goal of this function is to check, without loading any weights, that
    only the new tokens are decoded and that the tokens are counted
    """
    prompt_ids = torch.tensor([[1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2]])
    new_ids = torch.tensor([[5, 6, 7]])

    inputs = MagicMock()
    inputs.to.return_value = {"input_ids": prompt_ids}
    model = qwen_vl.QwenVL.__new__(qwen_vl.QwenVL)
    model.config = {"generation": {"max_new_tokens": 8}}
    model.image_size = {}
    model.device = "cpu"
    model.processor = MagicMock()
    model.processor.apply_chat_template.return_value = inputs
    model.processor.batch_decode.return_value = ["0.28"]
    model.model = MagicMock(config=SimpleNamespace(image_token_id=IMAGE_TOKEN_ID))
    model.model.generate.return_value = torch.cat([prompt_ids, new_ids], dim=1)

    result = model.generate("Which value?")

    assert result.text == "0.28"
    assert (result.prompt_tokens, result.image_tokens) == (4, 2)
    assert result.completion_tokens == 3
    assert result.latency_s >= 0
    decoded_ids = model.processor.batch_decode.call_args.args[0]
    assert decoded_ids.tolist() == new_ids.tolist()
