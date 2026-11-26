from __future__ import annotations

from llmops.bench import SuiteResult
from llmops.client import CompletionResult


def _result(ttft: float, total: float, completion: int = 10) -> CompletionResult:
    return CompletionResult(
        text="x" * completion,
        ttft_s=ttft,
        total_s=total,
        completion_tokens=completion,
        prompt_tokens=20,
    )


def test_from_runs_computes_median_ttft():
    results = [_result(0.10, 1.0), _result(0.20, 1.2), _result(0.30, 1.4)]
    suite = SuiteResult.from_runs("s", results)

    assert suite.runs == 3
    assert suite.ttft_ms_p50 == 200.0
    assert suite.ttft_ms_p90 == 300.0


def test_from_runs_handles_empty_results():
    suite = SuiteResult.from_runs("empty", [])

    assert suite.runs == 0
    assert suite.ttft_ms_p50 == 0.0
    assert suite.tokens_per_second_p50 == 0.0


def test_from_runs_single_result_does_not_break_p90():
    suite = SuiteResult.from_runs("one", [_result(0.5, 2.0)])

    assert suite.ttft_ms_p50 == 500.0
    assert suite.ttft_ms_p90 == 500.0


def test_tokens_per_second_math():
    # 10 completion tokens, 0.1s to first token, 1.1s total => 9 decode tokens / 1.0s
    suite = SuiteResult.from_runs("tps", [_result(0.1, 1.1, completion=10)])
    assert suite.tokens_per_second_p50 == 9.0
