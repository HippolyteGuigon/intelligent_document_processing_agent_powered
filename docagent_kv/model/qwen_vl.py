"""Load Qwen2.5-VL for local inference with transformers."""

import time
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from docagent_kv.model.generation import GenerationResult

CONFIG_PATH = "configs/qwen_vl.yaml"


def get_device(device: str = "auto") -> str:
    """
    The goal of this function is to pick the device to run the model on

    Arguments:
        -device: str: "auto" to pick the best available device, or an
        explicit device ("cuda", "mps", "cpu")
    Returns:
        -device: str: "cuda", "mps" (Apple Silicon) or "cpu"
    """
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class QwenVL:
    """
    The goal of this class is to load the Qwen2.5-VL model and its processor
    once, and to expose a simple generation method for inference
    """

    def __init__(self, config_path: str | Path = CONFIG_PATH):
        """
        The goal of this function is to load the model weights and processor
        from the parameters of a YAML config file

        Arguments:
            -config_path: str | Path: The path of the YAML config file
        Returns:
            -None
        """
        with open(config_path, encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        model_cfg, image_cfg = self.config["model"], self.config["image"]

        self.device = get_device(model_cfg["device"])
        dtype = (
            torch.float32
            if self.device == "cpu"
            else getattr(torch, model_cfg["dtype"])
        )
        # Resolution bounds, applied when the images are processed
        self.image_size = {
            "shortest_edge": image_cfg["min_pixels"],
            "longest_edge": image_cfg["max_pixels"],
        }
        self.processor = AutoProcessor.from_pretrained(model_cfg["model_id"])
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_cfg["model_id"], dtype=dtype, device_map=self.device
        ).eval()

    @torch.inference_mode()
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
            counts and the latency of the call (image processing included)
        """
        start = time.perf_counter()
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"size": self.image_size},
        ).to(self.model.device)

        output_ids = self.model.generate(**inputs, **self.config["generation"])
        prompt_ids = inputs["input_ids"]
        new_ids = output_ids[:, prompt_ids.shape[1] :]
        # Decoding reads the ids back on the CPU, so the GPU work is over
        # when the latency is measured
        text = self.processor.batch_decode(new_ids, skip_special_tokens=True)[0]
        latency_s = time.perf_counter() - start
        if self.device == "mps":
            # The buffers of a long document would otherwise stay reserved and
            # push the next calls into swap (memory is shared with the CPU)
            torch.mps.empty_cache()

        image_token_id = self.model.config.image_token_id
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_ids.shape[1],
            image_tokens=int((prompt_ids == image_token_id).sum()),
            completion_tokens=new_ids.shape[1],
            latency_s=latency_s,
        )
