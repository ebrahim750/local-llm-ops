"""Minimal streaming client for OpenAI-compatible inference servers.

Deliberately stdlib-only: the whole point of this tool is to measure a server
that is already running, and pulling in a HTTP library would add a dependency
for no measurable benefit.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field


class ServerError(RuntimeError):
    """Raised when the inference server returns a non-2xx response."""


@dataclass
class StreamEvent:
    """One parsed chunk from a server-sent-events response."""

    text: str
    at: float
    usage: dict | None = None
    done: bool = False


@dataclass
class CompletionResult:
    """Everything measured for a single request."""

    text: str = ""
    ttft_s: float | None = None
    total_s: float = 0.0
    chunk_times: list[float] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    @property
    def tokens_per_second(self) -> float | None:
        """Decode throughput, excluding the prefill phase."""
        if not self.completion_tokens or self.ttft_s is None:
            return None
        decode_window = self.total_s - self.ttft_s
        if decode_window <= 0:
            return None
        # The first token arrives at ttft; the remaining ones are decode work.
        remaining = max(self.completion_tokens - 1, 1)
        return remaining / decode_window


class InferenceClient:
    """Talks to any server exposing /v1/chat/completions with SSE streaming."""

    def __init__(self, base_url: str, model: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _request(self, prompt: str, max_tokens: int, temperature: float) -> urllib.request.Request:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        return urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )

    def stream(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> Iterator[StreamEvent]:
        """Yield parsed events as they arrive, timestamped with time.perf_counter."""
        request = self._request(prompt, max_tokens, temperature)
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:  # pragma: no cover - network path
            body = exc.read().decode("utf-8", "replace")[:200]
            raise ServerError(f"{exc.code} from server: {body}") from exc
        except urllib.error.URLError as exc:  # pragma: no cover - network path
            raise ServerError(f"cannot reach {self.base_url}: {exc.reason}") from exc

        with response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:") :].strip()
                if payload == "[DONE]":
                    yield StreamEvent(text="", at=time.perf_counter(), done=True)
                    return
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue

                choice = (event.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                yield StreamEvent(
                    text=text,
                    at=time.perf_counter(),
                    usage=event.get("usage"),
                    done=choice.get("finish_reason") is not None,
                )

    def complete(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> CompletionResult:
        """Run one streamed completion and return its measurements."""
        started = time.perf_counter()
        result = CompletionResult()

        for event in self.stream(prompt, max_tokens, temperature):
            if event.text:
                if result.ttft_s is None:
                    result.ttft_s = event.at - started
                result.text += event.text
                result.chunk_times.append(event.at)
            if event.usage:
                result.prompt_tokens = event.usage.get("prompt_tokens")
                result.completion_tokens = event.usage.get("completion_tokens")
            # Deliberately no break on finish_reason: with
            # stream_options.include_usage the token counts arrive in a
            # separate final chunk *after* the finish chunk, so stopping at
            # the first finish_reason loses them.

        result.total_s = time.perf_counter() - started
        if result.completion_tokens is None and result.text:
            # Fall back to a word-count estimate when the server omits usage.
            result.completion_tokens = len(result.text.split())
        return result
