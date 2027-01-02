"""Tests of the vLLM client. A part that is still a TO_DO is skipped."""

import base64
import functools
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml
from openai import omit
from PIL import Image

from docagent_kv.model import vllm_client
from docagent_kv.serving.fake_vllm import create_server

PREFIX = "data:image/png;base64,"


def skip_if_to_do(test):
    """Skips the test, instead of failing, while the code is not written."""

    @functools.wraps(test)
    def wrapper(*args, **kwargs):
        try:
            return test(*args, **kwargs)
        except NotImplementedError as error:
            pytest.skip(str(error))

    return wrapper


def make_config(base_url="http://127.0.0.1:1/v1", do_sample=False):
    return {
        "model": {"model_id": "qwen"},
        "generation": {"max_new_tokens": 8, "do_sample": do_sample},
        "serving": {"base_url": base_url, "timeout_s": 5},
    }


def make_chunk(content=None, usage=None):
    choices = []
    if usage is None:
        choices = [SimpleNamespace(delta=SimpleNamespace(content=content))]
    return SimpleNamespace(choices=choices, usage=usage)


@pytest.fixture
def server_config(tmp_path, monkeypatch):
    """Starts the fake server, and returns the path of a config that targets it."""
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    server = create_server("qwen", delay_s=0.02)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = tmp_path / "config.yaml"
    url = f"http://127.0.0.1:{server.server_port}/v1"
    path.write_text(yaml.safe_dump(make_config(url)), encoding="utf-8")
    yield path
    server.shutdown()
    server.server_close()


@skip_if_to_do
def test_to_do_1_encode_image_is_lossless():
    image = Image.effect_noise((40, 30), 80).convert("RGB")

    url = vllm_client.encode_image(image)

    assert url.startswith(PREFIX)
    data = base64.b64decode(url.removeprefix(PREFIX), validate=True)
    decoded = Image.open(io.BytesIO(data))
    assert decoded.size == (40, 30)
    assert decoded.tobytes() == image.tobytes()


@skip_if_to_do
def test_to_do_2_build_messages_puts_the_pages_first(monkeypatch):
    # Independent from TO_DO 1
    monkeypatch.setattr(vllm_client, "encode_image", lambda image: f"url-{image}")

    messages = vllm_client.build_messages("Which value?", ["page1", "page2"])

    assert messages == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "url-page1"}},
                {"type": "image_url", "image_url": {"url": "url-page2"}},
                {"type": "text", "text": "Which value?"},
            ],
        }
    ]


@pytest.mark.parametrize("do_sample", [False, True])
@skip_if_to_do
def test_to_do_3_open_stream_parameters(do_sample):
    client = vllm_client.VLLMClient.__new__(vllm_client.VLLMClient)
    client.config = make_config(do_sample=do_sample)
    client.model_id = "qwen"
    client.client = MagicMock()
    create = client.client.chat.completions.create

    stream = client._open_stream([{"role": "user", "content": []}])

    assert stream is create.return_value
    sent = create.call_args.kwargs
    assert sent["model"] == "qwen"
    assert sent["messages"] == [{"role": "user", "content": []}]
    assert sent["max_tokens"] == 8
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}
    if do_sample:
        assert sent.get("temperature", omit) is omit
    else:
        assert sent["temperature"] == 0


@skip_if_to_do
def test_to_do_4_read_stream():
    usage = SimpleNamespace(prompt_tokens=120)
    times = {}

    def stream():
        yield make_chunk("")
        times["before"] = time.perf_counter()
        yield make_chunk("0.")
        times["after"] = time.perf_counter()
        yield make_chunk("28")
        yield make_chunk(None)
        yield make_chunk(usage=usage)

    result = vllm_client.read_stream(stream())

    assert result.text == "0.28"
    assert result.usage is usage
    # The empty first chunk is not a token
    assert times["before"] <= result.first_token_at <= times["after"]


@skip_if_to_do
def test_to_do_4_read_stream_of_an_empty_answer():
    result = vllm_client.read_stream([make_chunk(""), make_chunk(usage=object())])
    assert (result.text, result.first_token_at) == ("", None)


@skip_if_to_do
def test_to_do_4_read_stream_requires_the_usage():
    with pytest.raises(ValueError):
        vllm_client.read_stream([make_chunk("0.28")])


@skip_if_to_do
def test_to_do_5_generate_with_the_fake_server(server_config):
    client = vllm_client.VLLMClient(server_config)
    images = [Image.new("RGB", (30, 40)), Image.new("RGB", (50, 60))]

    result = client.generate("Which value?", images)

    assert result.text == "2 image(s) 30x40 50x60"
    assert (result.prompt_tokens, result.image_tokens) == (220, 200)
    assert result.completion_tokens == 3
    # A pause comes before each of the 6 chunks, the first token is the second
    assert 0.03 < result.ttft_s < result.latency_s - 0.05


@skip_if_to_do
def test_to_do_5_generate_with_an_empty_answer():
    usage = SimpleNamespace(
        prompt_tokens=20, completion_tokens=1, prompt_tokens_details=None
    )
    client = vllm_client.VLLMClient.__new__(vllm_client.VLLMClient)
    client.config = make_config()
    client.model_id = "qwen"
    client.client = MagicMock()
    create = client.client.chat.completions.create
    create.return_value = [make_chunk(""), make_chunk(usage=usage)]

    result = client.generate("Which value?")

    assert (result.text, result.ttft_s) == ("", None)
    assert result.latency_s > 0


def test_client_rejects_another_model(server_config):
    config = yaml.safe_load(server_config.read_text(encoding="utf-8"))
    config["model"]["model_id"] = "other"
    server_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected other"):
        vllm_client.VLLMClient(server_config)


def test_client_explains_that_the_server_is_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(make_config()), encoding="utf-8")
    with pytest.raises(ConnectionError, match="make serve_vllm"):
        vllm_client.VLLMClient(path)


def test_count_image_tokens_without_image():
    usage = SimpleNamespace(prompt_tokens_details=None)
    assert vllm_client.count_image_tokens(usage) == 0
