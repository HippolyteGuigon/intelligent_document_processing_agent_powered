"""Imitate the vLLM API without any model, to develop the client without a GPU.

The answers only describe the images received: they are useless for the scores.
"""

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import yaml
from PIL import Image

CONFIG_PATH = "configs/qwen_vl.yaml"
PNG_PREFIX = "data:image/png;base64,"
IMAGE_TOKENS = 100
TEXT_TOKENS = 20


def read_images(body: dict) -> list[Image.Image]:
    """
    The goal of this function is to decode the images of a request, and to
    reject a request that the evaluation could not use

    Arguments:
        -body: dict: The JSON body of the request
    Returns:
        -images: list[Image.Image]: The images, in the order of the message
    """
    if not body.get("stream"):
        raise ValueError("Expected stream=True")
    (message,) = body["messages"]
    parts = message["content"]
    types = [part["type"] for part in parts]
    if types != ["image_url"] * (len(parts) - 1) + ["text"]:
        raise ValueError(f"Expected the images, then the text, got {types}")
    images = []
    for part in parts[:-1]:
        url = part["image_url"]["url"]
        if not url.startswith(PNG_PREFIX):
            raise ValueError(f"Expected a PNG data URL, got {url[:30]!r}")
        data = base64.b64decode(url.removeprefix(PNG_PREFIX), validate=True)
        images.append(Image.open(io.BytesIO(data)))
    return images


def build_chunks(body: dict) -> list[dict]:
    """
    The goal of this function is to write the chunks in the order used by vLLM:
    the role with an empty text, the text, then the usage without any choice

    Arguments:
        -body: dict: The JSON body of the request
    Returns:
        -chunks: list[dict]: The chunks of the answer
    """
    images = read_images(body)
    sizes = " ".join(f"{image.width}x{image.height}" for image in images)
    words = [f"{len(images)}", " image(s)", f" {sizes}"]
    base = {
        "id": "fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": body["model"],
    }

    def choice(delta: dict, reason: str | None = None) -> dict:
        return {
            **base,
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }

    chunks = [choice({"role": "assistant", "content": ""})]
    chunks += [choice({"content": word}) for word in words]
    chunks.append(choice({"content": ""}, "stop"))
    if (body.get("stream_options") or {}).get("include_usage"):
        image_tokens = IMAGE_TOKENS * len(images)
        prompt_tokens = TEXT_TOKENS + image_tokens
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(words),
            "total_tokens": prompt_tokens + len(words),
            "prompt_tokens_details": {"multimodal_tokens": {"image": image_tokens}},
        }
        chunks.append({**base, "choices": [], "usage": usage})
    return chunks


def create_server(model_id: str, port: int = 0, delay_s: float = 0.02):
    """
    The goal of this function is to create the server, without starting it

    Arguments:
        -model_id: str: The name of the served model
        -port: int: The port, 0 for any free port
        -delay_s: float: The pause before each chunk
    Returns:
        -server: ThreadingHTTPServer: The server
    """

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def send_json(self, status: int, content: dict) -> None:
            data = json.dumps(content).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            model = {"id": model_id, "object": "model", "created": 0}
            self.send_json(
                200, {"object": "list", "data": [{**model, "owned_by": "fake"}]}
            )

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                chunks = build_chunks(body)
            except (KeyError, TypeError, ValueError) as error:
                self.send_json(400, {"error": {"message": repr(error)}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                time.sleep(delay_s)
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    """
    The goal of this function is to start the fake server from the command line
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=Path(CONFIG_PATH))
    args = parser.parse_args()

    config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    base_url = config["serving"]["base_url"]
    server = create_server(config["model"]["model_id"], urlparse(base_url).port)
    print(f"Fake vLLM server (no model) at {base_url}, Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
