import json
from pathlib import Path

import pytest
import yaml

from docagent_kv.serving.serve_vllm import build_arguments


@pytest.mark.parametrize("path", ["configs/qwen_vl.yaml", "configs/qwen_vl_3b.yaml"])
def test_build_arguments_follows_the_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))

    arguments = build_arguments(config)

    def value(option):
        return arguments[arguments.index(option) + 1]

    assert arguments[:2] == ["serve", config["model"]["model_id"]]
    assert json.loads(value("--mm-processor-kwargs")) == config["image"]
    assert json.loads(value("--limit-mm-per-prompt")) == {"image": 20}
    assert value("--port") == "8000"
    assert value("--host") == "127.0.0.1"
    # The caches are the subject of Phase 2, the reference does without them
    assert "--no-enable-prefix-caching" in arguments
    assert value("--mm-processor-cache-gb") == "0"

    config["serving"]["enable_prefix_caching"] = True
    assert "--enable-prefix-caching" in build_arguments(config)
