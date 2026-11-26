from __future__ import annotations

from llmops.bench import BenchmarkReport, SuiteResult
from llmops.report import load, save, to_comparison, to_markdown


def _report(model: str = "test-model") -> BenchmarkReport:
    return BenchmarkReport(
        model=model,
        base_url="http://127.0.0.1:8080",
        runs_per_prompt=3,
        warmup_requests=1,
        host="Linux x86_64",
        python="3.12.4",
        suites=[
            SuiteResult(
                name="short-qa",
                runs=3,
                ttft_ms_p50=120.0,
                ttft_ms_p90=150.0,
                tokens_per_second_p50=42.5,
                latency_ms_p50=900.0,
                prompt_tokens_p50=20.0,
                completion_tokens_p50=128.0,
            )
        ],
    )


def test_markdown_contains_table_row():
    md = to_markdown(_report())

    assert "| Suite" in md
    assert "short-qa" in md
    assert "42.5" in md
    assert "GPU metrics: unavailable" in md


def test_markdown_reports_gpu_when_present():
    report = _report()
    report.peak_gpu_memory_mib = 5120
    report.gpu_memory_total_mib = 8192
    report.peak_gpu_utilization_pct = 87

    md = to_markdown(report)

    assert "5120 MiB" in md
    assert "87%" in md


def test_save_and_load_roundtrip(tmp_path):
    original = _report()
    json_path, md_path = save(original, tmp_path)

    assert json_path.exists() and md_path.exists()
    restored = load(json_path)

    assert restored.model == original.model
    assert restored.suites[0].ttft_ms_p50 == original.suites[0].ttft_ms_p50


def test_comparison_lists_every_model():
    md = to_comparison({"8b-q4": _report("8b-q4"), "14b-q4": _report("14b-q4")})

    assert "8b-q4" in md
    assert "14b-q4" in md
