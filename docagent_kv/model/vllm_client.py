"""Query Qwen2.5-VL served by vLLM, through its OpenAI-compatible API.

The parts marked TO_DO are left to write. They are independent, and each one is
checked by a test of tests/model/test_vllm_client.py:

    uv run pytest tests/model/test_vllm_client.py -v -rs

The links point to vLLM v0.36.0, the version started by `make serve_vllm`.
"""

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from openai import APIConnectionError, OpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from PIL import Image

from docagent_kv.model.generation import GenerationResult

CONFIG_PATH = "configs/qwen_vl.yaml"


@dataclass(frozen=True)
class StreamResult:
    """
    The goal of this class is to carry what is read from a streamed answer

    Arguments:
        -text: str: The whole generated text
        -first_token_at: float | None: The time.perf_counter() value when the
        first piece of text arrived, None if the answer is empty
        -usage: CompletionUsage: The token counts sent by the server
    """

    text: str
    first_token_at: float | None
    usage: CompletionUsage


def encode_image(image: Image.Image) -> str:
    """
    The goal of this function is to turn an image into a data URL, the format
    used to send a local image inside a JSON request

    Arguments:
        -image: Image.Image: The page, at its original resolution
    Returns:
        -url: str: "data:image/png;base64,<encoded bytes>"
    """
    # TO_DO 1: encode the image (imports to add: base64, io).
    #   a. Save the image as PNG in a memory buffer (io.BytesIO). PNG is
    #      lossless: JPEG would change the pixels, so the answers could differ
    #      from the transformers backend.
    #   b. Encode the bytes in base64, then decode them to get a str.
    #   c. Add the "data:image/png;base64," prefix.
    # Do not resize the image: the server does it (--mm-processor-kwargs).
    #
    # Examples:
    #   - base64 encoding of a file, by vLLM:
    #     https://github.com/vllm-project/vllm/blob/v0.36.0/examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py#L53-L60
    #   - Image.save, which accepts a buffer when the format is given:
    #     https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.save
    raise NotImplementedError("TO_DO 1: encode_image")


def build_messages(prompt: str, images: Sequence[Image.Image]) -> list[dict]:
    """
    The goal of this function is to write the conversation in the OpenAI format

    Arguments:
        -prompt: str: The question or instruction for the model
        -images: Sequence[Image.Image]: The images to send with the prompt
    Returns:
        -messages: list[dict]: A single user message
    """
    # TO_DO 2: build one message with the "user" role, whose "content" is a list
    # of parts:
    #   a. one {"type": "image_url", "image_url": {"url": ...}} per image, in
    #      the order of the pages,
    #   b. then one {"type": "text", "text": ...} with the prompt.
    # The images come first, as in QwenVL.generate: another order would give
    # another prompt, and in Phase 2 the prefix cache could no longer reuse the
    # pages from one question to the next.
    #
    # Examples:
    #   - several images in one message (run_multi_image, which puts the text
    #     first, unlike here):
    #     https://github.com/vllm-project/vllm/blob/v0.36.0/examples/generate/multimodal/openai_chat_completion_client_for_multimodal.py#L174-L200
    #   - the same conversation for transformers: QwenVL.generate, in
    #     docagent_kv/model/qwen_vl.py
    raise NotImplementedError("TO_DO 2: build_messages")


def read_stream(stream: Iterable[ChatCompletionChunk]) -> StreamResult:
    """
    The goal of this function is to read an answer piece by piece, and to note
    when its first token arrives

    Arguments:
        -stream: Iterable[ChatCompletionChunk]: The chunks sent by the server
    Returns:
        -result: StreamResult: The text, the time of the first token, the usage
    """
    # TO_DO 4: loop over the chunks (import to add: time).
    #   a. The text of a chunk is in chunk.choices[0].delta.content.
    #   b. The first chunk only announces the role and its content is empty: the
    #      first token is the first NON-EMPTY content. Note time.perf_counter()
    #      at that moment, once.
    #   c. The last chunk has an empty `choices` list and carries chunk.usage:
    #      reading choices[0] without checking raises an IndexError.
    #   d. Raise a ValueError if no usage was received, rather than returning
    #      wrong token counts.
    #
    # Examples:
    #   - loop over a stream, by vLLM:
    #     https://github.com/vllm-project/vllm/blob/v0.36.0/examples/reasoning/openai_chat_completion_with_reasoning_streaming.py#L46-L70
    #   - time to first token and usage chunk, by OpenAI:
    #     https://cookbook.openai.com/examples/how_to_stream_completions
    raise NotImplementedError("TO_DO 4: read_stream")


def count_image_tokens(usage: CompletionUsage) -> int:
    """
    The goal of this function is to read the number of image tokens, a vLLM
    addition to the OpenAI format (--enable-prompt-tokens-details)

    Arguments:
        -usage: CompletionUsage: The token counts sent by the server
    Returns:
        -count: int: The number of image tokens, 0 for a text-only prompt
    """
    details = usage.prompt_tokens_details
    counts = getattr(details, "multimodal_tokens", None) or {}
    return counts.get("image", 0)


class VLLMClient:
    """
    The goal of this class is to answer prompts with a vLLM server, with the
    same generate method as QwenVL
    """

    def __init__(self, config_path: str | Path = CONFIG_PATH):
        """
        The goal of this function is to connect to the server described in a
        YAML config file, and to check that it serves the expected model

        Arguments:
            -config_path: str | Path: The path of the YAML config file, the
            same as the one given to `make serve_vllm`
        Returns:
            -None
        """
        with open(config_path, encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        self.model_id = self.config["model"]["model_id"]
        serving_cfg = self.config["serving"]
        # The environment variable targets a remote GPU without editing the YAML
        self.base_url = os.environ.get("VLLM_BASE_URL", serving_cfg["base_url"])
        self.device = "vllm"
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
            timeout=serving_cfg["timeout_s"],
            # A silent retry would be counted in the latency
            max_retries=0,
        )
        self._check_server()

    def _check_server(self) -> None:
        """
        The goal of this function is to fail early, with a clear message, when
        the server is not started or serves another model
        """
        try:
            served = [model.id for model in self.client.models.list()]
        except APIConnectionError as error:
            raise ConnectionError(
                f"No vLLM server at {self.base_url}, run `make serve_vllm` first"
            ) from error
        if self.model_id not in served:
            raise ValueError(f"Expected {self.model_id}, the server has {served}")

    def _open_stream(self, messages: list[dict]) -> Iterable[ChatCompletionChunk]:
        """
        The goal of this function is to send the request to the server

        Arguments:
            -messages: list[dict]: The result of build_messages
        Returns:
            -stream: Iterable[ChatCompletionChunk]: The chunks of the answer
        """
        # TO_DO 3: return self.client.chat.completions.create(...), with (import to
        # add: omit, from openai):
        #   a. model (self.model_id) and messages,
        #   b. max_tokens, from self.config["generation"]["max_new_tokens"],
        #   c. temperature=0 when self.config["generation"]["do_sample"] is false:
        #      this is greedy decoding, the only way to compare both backends.
        #      Leave the temperature out otherwise (omit),
        #   d. stream=True, to receive the tokens one by one and measure the
        #      time to first token,
        #   e. stream_options={"include_usage": True}, without which a stream
        #      does not contain the token counts.
        #
        # Examples:
        #   - streamed request to vLLM:
        #     https://github.com/vllm-project/vllm/blob/v0.36.0/examples/reasoning/openai_chat_completion_with_reasoning_streaming.py#L46
        #   - every parameter of the request:
        #     https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
        raise NotImplementedError("TO_DO 3: _open_stream")

    def generate(
        self, prompt: str, images: Sequence[Image.Image] = ()
    ) -> GenerationResult:
        """
        The goal of this function is to answer a prompt about zero or more
        images (e.g. the pages of a document)

        Arguments:
            -prompt: str: The question or instruction for the model
            -images: Sequence[Image.Image]: The images to send with the prompt
        Returns:
            -result: GenerationResult: The generated text, with the token
            counts, the latency of the call (image encoding included) and the
            time to first token
        """
        # TO_DO 5: assemble the previous steps (import to add: time).
        #   a. Start the clock (time.perf_counter()) BEFORE encoding the images,
        #      because QwenVL also includes the image processing.
        #   b. Call build_messages, self._open_stream, then read_stream.
        #   c. Stop the clock once the stream is entirely read.
        #   d. Return a GenerationResult. ttft_s is a duration since the start
        #      (or None), and count_image_tokens gives image_tokens.
        #
        # Example: the end of QwenVL.generate, in docagent_kv/model/qwen_vl.py
        raise NotImplementedError("TO_DO 5: generate")
