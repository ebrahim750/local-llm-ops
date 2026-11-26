"""Rendering benchmark reports as markdown and comparing saved runs."""

from __future__ import annotations

import json
from pathlib import Path

from .bench import BenchmarkReport, SuiteResult

_HEADER = (
    "| Suite | Runs | TTFT p50 (ms) | TTFT p90 (ms) | Tok/s p50 | Latency p50 (ms) | "
    "Prompt tok | Completion tok |"
)
_DIVIDER = "|---|---|---|---|---|---|---|---|"


def to_markdown(report: BenchmarkReport) -> str:
    """Render a single report as a markdown document."""
    lines = [
        f"# Benchmark: {report.model}",
        "",
        f"- Endpoint: `{report.base_url}`",
        f"- Runs per prompt: {report.runs_per_prompt} (warmup {report.warmup_requests})",
        f"- Host: {report.host} / Python {report.python}",
    ]
    if report.peak_gpu_memory_mib:
        share = 100 * report.peak_gpu_memory_mib / max(report.gpu_memory_total_mib, 1)
        lines.append(
            f"- Peak GPU memory: {report.peak_gpu_memory_mib} MiB "
            f"of {report.gpu_memory_total_mib} MiB ({share:.0f}%)"
        )
        lines.append(f"- Peak GPU utilisation: {report.peak_gpu_utilization_pct}%")
    else:
        lines.append("- GPU metrics: unavailable (no nvidia-smi)")

    lines += ["", _HEADER, _DIVIDER]
    for suite in report.suites:
        lines.append(_row(suite))
    lines.append("")
    lines.append(
        "_TTFT is time to first token. Tok/s excludes prefill, so it measures decode "
        "throughput rather than the whole request._"
    )
    return "\n".join(lines)


def _row(suite: SuiteResult) -> str:
    return (
        f"| {suite.name} | {suite.runs} | {suite.ttft_ms_p50} | {suite.ttft_ms_p90} | "
        f"{suite.tokens_per_second_p50} | {suite.latency_ms_p50} | "
        f"{suite.prompt_tokens_p50} | {suite.completion_tokens_p50} |"
    )


def to_comparison(reports: dict[str, BenchmarkReport]) -> str:
    """Render several reports side by side, one row per suite per model."""
    lines = [
        "# Inference comparison",
        "",
        "| Model | Suite | TTFT p50 (ms) | Tok/s p50 | Peak GPU (MiB) |",
        "|---|---|---|---|---|",
    ]
    for label, report in reports.items():
        for suite in report.suites:
            lines.append(
                f"| {label} | {suite.name} | {suite.ttft_ms_p50} | "
                f"{suite.tokens_per_second_p50} | {report.peak_gpu_memory_mib or '-'} |"
            )
    lines.append("")
    return "\n".join(lines)


def save(report: BenchmarkReport, directory: str | Path) -> tuple[Path, Path]:
    """Write `<model>.json` and `<model>.md`; return both paths."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    stem = report.model.replace("/", "_").replace(":", "_")
    json_path = out / f"{stem}.json"
    md_path = out / f"{stem}.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report) + "\n", encoding="utf-8")
    return json_path, md_path


def load(path: str | Path) -> BenchmarkReport:
    """Load a report previously written by `save`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    suites = [SuiteResult(**entry) for entry in raw.pop("suites", [])]
    return BenchmarkReport(suites=suites, **raw)
