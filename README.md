# local-llm-ops

A small benchmarking harness for self-hosted LLM inference servers. Point it at
any server that speaks the OpenAI chat-completions API with SSE streaming —
llama.cpp, vLLM, Ollama, LM Studio — and get comparable numbers for time to
first token, decode throughput and peak GPU memory.

The point is answering "is this quantisation faster, and how much VRAM does it
actually cost" with measurements instead of impressions.

## What it measures

| Metric | Why it matters |
|---|---|
| **TTFT** (p50 / p90) | Prefill speed. Decides whether a chat UI feels responsive |
| **Tokens/sec** | Decode throughput, *excluding* prefill |
| **Latency** (p50) | End-to-end wall time for the request |
| **Peak GPU memory** | What the model actually costs on the card, not what the file size suggests |
| **Peak GPU utilisation** | Whether you are compute-bound or memory-bound |

TTFT and tokens/sec are deliberately separate: a single "tokens per second"
figure hides the difference between slow prefill and slow decode, which are
different problems with different fixes.

## Install

```bash
git clone https://github.com/ebrahim750/local-llm-ops
cd local-llm-ops
uv venv && source .venv/bin/activate
uv pip install -e .
```

Python 3.11+. The only runtime dependency is PyYAML; everything else is stdlib.

## Quick start

Start a llama.cpp server with metrics enabled:

```bash
llama-server -m models/qwen3-8b-q4_k_m.gguf --port 8080 -ngl 99
```

Copy the example config, then run:

```bash
cp configs/models.example.yaml configs/models.yaml
$EDITOR configs/models.yaml     # set model name, suites, run count

llmops bench --config configs/models.yaml --out results/
```

Output:

```
# Benchmark: qwen3-8b-q4_k_m

- Endpoint: `http://127.0.0.1:8080`
- Runs per prompt: 3 (warmup 1)
- Host: Linux x86_64 / Python 3.12.4
- Peak GPU memory: 5120 MiB of 8192 MiB (62%)
- Peak GPU utilisation: 87%

| Suite | Runs | TTFT p50 (ms) | TTFT p90 (ms) | Tok/s p50 | Latency p50 (ms) | Prompt tok | Completion tok |
|---|---|---|---|---|---|---|---|
| short-qa | 6 | 118.4 | 141.9 | 41.2 | 902.0 | 21.0 | 128.0 |
| long-generation | 3 | 131.7 | 133.0 | 39.8 | 12960.0 | 24.0 | 512.0 |
```

*(Illustrative output — run it against your own server for real numbers.)*

Two files land in `results/`: a JSON report and the markdown above.

## Comparing models

```bash
llmops bench --config configs/qwen3-8b.yaml --out results/
llmops bench --config configs/qwen3-14b.yaml --out results/
llmops compare results/qwen3-8b-q4_k_m.json results/qwen3-14b-q4_k_m.json
```

## CLI

```
llmops bench --config FILE [--base-url URL] [--runs N] [--out DIR] [--json]
llmops compare REPORT.json [REPORT.json ...]
```

`--json` prints the machine-readable report only, which is what you want in a
script or a CI job. `--runs` and `--base-url` override the config file without
editing it.

## Config format

```yaml
model: qwen3-8b-q4_k_m        # must match the server's model name
base_url: http://127.0.0.1:8080
runs: 3                       # repetitions per prompt
warmup: 1                     # discarded requests, to warm caches and clocks

suites:
  - name: short-qa
    max_tokens: 128
    temperature: 0.0
    prompts:
      - "Explain the difference between TCP and UDP in two sentences."
```

Multiple suites let you separate prompt-bound behaviour from decode-bound
behaviour instead of averaging them into one misleading number.

## Design notes

**Warmup runs are discarded, not counted.** The first request to a freshly
started server pays for CUDA context creation, weight paging and prompt-cache
misses. Counting it produces numbers nobody can reproduce.

**Stdlib HTTP, no `requests`.** The tool measures a server that is already
running; adding a client library would only add a dependency to install before
you can take a measurement. `urllib` streams fine.

**Percentiles, not means.** p90 catches the tail that a mean hides. A model that
is fast on average but stalls every fifth request feels broken to a user.

**GPU sampling is optional and thread-based.** `nvidia-smi` is polled at 200 ms
in a background thread for the duration of the run; on a box without a driver it
returns `None` and the report says `GPU metrics: unavailable` rather than
fabricating a zero.

**Usage block or estimate.** Token counts come from the server's `usage` field.
If a server omits it, the report falls back to a word count and the numbers are
marked by the run's `usage` source — treat those as approximate.

## Tests

```bash
python -m pytest
```

The client tests run against a real socket: `tests/conftest.py` starts a
threaded HTTP server that emits SSE chunks, so stream parsing, timing and usage
handling are exercised over the wire rather than mocked at the function level.

## Licence

MIT
