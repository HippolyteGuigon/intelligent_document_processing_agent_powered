"""Start a vLLM server with the parameters of a YAML config file."""

import argparse
import json
import os
import shlex
from pathlib import Path
from urllib.parse import urlparse

import yaml

CONFIG_PATH = "configs/qwen_vl.yaml"
# vLLM pins its own torch version, hence an environment separate from the project
VLLM_VERSION = "0.36.0"
VLLM_COMMAND = f"uv tool run --python 3.12 --from vllm=={VLLM_VERSION} vllm"


def build_arguments(config: dict) -> list[str]:
    """
    The goal of this function is to translate the config into the arguments of
    `vllm serve`, so that both backends share the same parameters

    Arguments:
        -config: dict: The content of the YAML config file
    Returns:
        -arguments: list[str]: The command line, without the vllm executable
    """
    model_cfg, image_cfg = config["model"], config["image"]
    serving_cfg = config["serving"]
    prefix_caching = serving_cfg["enable_prefix_caching"]
    return [
        "serve",
        model_cfg["model_id"],
        # Only reachable from this machine: use an SSH tunnel from another one
        *("--host", "127.0.0.1"),
        *("--port", str(urlparse(serving_cfg["base_url"]).port)),
        *("--dtype", model_cfg["dtype"]),
        *("--max-model-len", str(serving_cfg["max_model_len"])),
        *("--gpu-memory-utilization", str(serving_cfg["gpu_memory_utilization"])),
        *("--limit-mm-per-prompt", json.dumps({"image": serving_cfg["max_images"]})),
        # Same resolution bounds as the transformers backend
        *(
            "--mm-processor-kwargs",
            json.dumps(
                {
                    "min_pixels": image_cfg["min_pixels"],
                    "max_pixels": image_cfg["max_pixels"],
                }
            ),
        ),
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        *("--mm-processor-cache-gb", str(serving_cfg["mm_processor_cache_gb"])),
        # Number of image tokens in the usage of each answer
        "--enable-prompt-tokens-details",
    ]


def main() -> None:
    """
    The goal of this function is to start the server from the command line
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=Path(CONFIG_PATH))
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the command without running it"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    command = [
        *shlex.split(os.environ.get("VLLM_COMMAND", VLLM_COMMAND)),
        *build_arguments(config),
    ]
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        # The server replaces this process, and receives Ctrl+C directly
        os.execvp(command[0], command)


if __name__ == "__main__":
    main()
