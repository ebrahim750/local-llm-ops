from __future__ import annotations

import pytest

from llmops.client import InferenceClient, ServerError


def test_stream_yields_text_chunks(fake_server):
    client = InferenceClient(fake_server, "test-model")
    events = [e for e in client.stream("hello") if e.text]

    assert len(events) == 4
    assert "".join(e.text for e in events) == "Alpha beta gamma delta"


def test_completion_measures_first_token_and_totals(fake_server):
    client = InferenceClient(fake_server, "test-model")
    result = client.complete("hello", max_tokens=16)

    assert result.ttft_s is not None
    assert result.ttft_s > 0
    assert result.total_s >= result.ttft_s
    assert result.text == "Alpha beta gamma delta"


def test_completion_reads_usage_block(fake_server):
    client = InferenceClient(fake_server, "test-model")
    result = client.complete("hello")

    assert result.prompt_tokens == 11
    assert result.completion_tokens == 4


def test_tokens_per_second_excludes_prefill(fake_server):
    client = InferenceClient(fake_server, "test-model")
    result = client.complete("hello")

    tps = result.tokens_per_second
    assert tps is not None
    # 4 completion tokens, the first arrives at ttft, so 3 are decode work
    # spread across (total - ttft).
    expected = (result.completion_tokens - 1) / (result.total_s - result.ttft_s)
    assert tps == pytest.approx(expected, rel=1e-6)


def test_unreachable_server_raises():
    client = InferenceClient("http://127.0.0.1:1", "test-model", timeout=2)
    with pytest.raises(ServerError, match="cannot reach"):
        list(client.stream("hello"))
