# docagent_kv
The goal of this repository is to build an agentic system for multimodal document processing, then to study and reduce its end-to-end latency, with a focus on KV cache reuse across agent steps.

The project runs in two phases:

1. **Agentic document processing**: a vision-language agent that answers questions and extracts information from multi-page documents by deciding which tools to call (OCR, crop/zoom, table extraction, verification) and when it is confident enough to stop.
2. **Latency and KV cache optimization**: once the agent works, the serving stack underneath is profiled and optimized so that the agent loop stops recomputing state it has already seen.

Most existing work on KV caching for agents targets text-only workloads (web search, coding). Document agents are a harsher case: every page costs thousands of image tokens, and every zoom or crop adds more. Phase 2 measures where the latency goes in that setting and evaluates which serving-side techniques actually help, without degrading answer quality.

Only public datasets and open-weight models are used.

## Build Status

The project is under active development.

### Phase 1 — Agentic document processing *(in progress)*

- **Model serving**: an open-weight VLM (e.g. a Qwen-VL family model) served locally with vLLM behind an OpenAI-compatible API.
- **Agent loop**: a hand-written ReAct-style loop (no agent framework) with structured JSON tool calls, a step budget and explicit stop conditions.
- **Tools**:
  - page OCR (text + bounding boxes);
  - crop/zoom on a region of a page, sent back to the VLM at higher resolution;
  - table extraction;
  - in-document search across pages;
  - a consistency checker (e.g. line items vs. total, date formats, cross-page references).
- **Confidence and escalation**: a confidence score per extracted field and per trajectory; the agent retries, verifies or flags the document for human review below a threshold. Calibration is measured (ECE, risk–coverage curves), not assumed.
- **Tracing**: every run emits a full trace (prompts, tool calls, tool durations, token counts, image tokens per step). These traces are the input of Phase 2.
- **Datasets**: public document QA and extraction benchmarks — DocVQA, MP-DocVQA (multi-page), InfographicVQA, FUNSD and CORD. Each dataset's license is checked before use.
- **Evaluation**: task accuracy (ANLS / exact match / field-level F1), calibration, number of steps and cost per document, compared against a non-agentic baseline (a single VLM call per document).

### Phase 2 — Latency and KV cache optimization *(planned)*

- **Baseline**: the Phase 1 agent served on vLLM with every cache optimization disabled, used as the reference point for all ablations.
- **Profiling**: per-step breakdown of latency into vision encoding, prefill, decode, tool execution, queueing and prefix recomputation after a tool call.
- **Optimizations**, each evaluated in isolation and then combined:
  - **Context ordering**: stable content (system prompt, tool schemas, page images) pinned at the start of the context, dynamic content (tool results, scratchpad) appended at the end, to maximize prefix-cache hits.
  - **KV retention during tool calls**: keep the KV cache of a paused agent in GPU memory for a time-to-live derived from the expected tool duration and the cost of recomputation, instead of letting it be evicted (in the spirit of CacheTTL).
  - **Vision encoder caching**: never re-encode a page already seen in the session; reuse embeddings for overlapping crops.
  - **KV offloading**: CPU/disk offloading of evicted prefixes with LMCache.
  - **Speculative decoding** on tool calls, whose JSON structure is highly predictable.
  - **Parallel tool execution**: independent tool calls (e.g. one per page) dispatched concurrently.
- **Engines compared**: vLLM (automatic prefix caching) vs. SGLang (RadixAttention).
- **Benchmark harness**: recorded Phase 1 traces are replayed against each serving configuration, both single-user and under concurrent load.
- **Metrics**: time to first token, end-to-end latency per document, prefix-cache hit rate, GPU memory usage, throughput under load, and task accuracy. No optimization is reported without its effect on accuracy.
- **Write-up**: a technical blog post and a workshop-style paper with the full ablation tables.

Throughout the project, if you see any improvements that could be made in the code, do not hesitate to reach out at hippolyte.auguste.guigon@gmail.com . I will be delighted to get some useful insights !

## Code style

The project adheres to PEP-8 (https://peps.python.org/pep-0008/) coding conventions and uses Ruff (https://docs.astral.sh/ruff/) for linting and import sorting. Code quality checks are automatically enforced during commits via the `.pre-commit-config.yaml` configuration.

## Liens utiles

- Benchmark results: *coming soon*
- Blog post: *coming soon*

## Installation

A CUDA GPU is required to serve the model (24 GB minimum for a ~7B VLM; more for the concurrency experiments of Phase 2).

```bash
uv sync
```

SGLang and LMCache are optional extras, only needed for the Phase 2 engine and offloading comparisons:

```bash
uv sync --extra sglang --extra lmcache
```

## Screenshot

## How to use ?

Phase 1 — run the agent:

```bash
make download_data              # fetch the public datasets
make serve_vllm                 # start the VLM on vLLM
make run_agent                  # run the agent on a dataset split and record traces
make evaluate                   # non-agentic baseline (ANLS, exact match, latency)
make compare_pages ALL=... ORACLE=...  # cost of finding the right page, by document length
make run_pytest                 # run the test suite
```

`make evaluate` runs Qwen2.5-VL-3B on 50 DocVQA validation questions by default, and writes one JSON line per question in `traces/`. For the reference run on a CUDA GPU (`NUM_SAMPLES=0` evaluates the full split):

```bash
make evaluate MODEL_CONFIG=configs/qwen_vl.yaml NUM_SAMPLES=0
```

Multi-page evaluation — the same questions are asked twice, with every page of the document (`all`) then with only the page of the answer (`oracle`). The gap between both scores is what the search of the right page costs:

```bash
make evaluate DATASET=mp_docvqa PAGES=all NUM_SAMPLES=200
make evaluate DATASET=mp_docvqa PAGES=oracle NUM_SAMPLES=200
make compare_pages ALL=traces/<all run>.jsonl ORACLE=traces/<oracle run>.jsonl
```

vLLM backend — the same evaluation through a vLLM server (CUDA GPU), then the comparison with transformers. `make serve_fake_vllm` replaces the server by an imitation without any model, to develop the client on a laptop:

```bash
make serve_vllm                 # in another terminal
make evaluate BACKEND=vllm
make compare_backends REF=traces/<transformers run>.jsonl NEW=traces/<vllm run>.jsonl
```

`DATASET` accepts `docvqa`, `mp_docvqa` and `infographicvqa`. `MAX_PAGES=8` skips longer documents: a 20-page document needs about 19 GB of memory with the 3B model.

Phase 2 — latency benchmarks:

```bash
make serve_sglang               # start the VLM on SGLang
make replay_bench CONFIG=...    # replay recorded traces against a serving config
make report                     # aggregate results into latency / accuracy tables for report
```

Serving configurations (cache on/off, TTL policy, offloading, speculative decoding, etc.) live in `configs/`, one YAML file per ablation, so that every reported number can be reproduced from a single command.
