"""Runs the prompt suites and aggregates timings."""

from __future__ import annotations

import math
import platform
import statistics
from dataclasses import asdict, dataclass, field

from .client import CompletionResult, InferenceClient
from .config import RunConfig
from .gpu import GpuSampler


@dataclass
class SuiteResult:
    """Aggregate statistics for one prompt suite."""

    name: str
    runs: int
    ttft_ms_p50: float
    ttft_ms_p90: float
    tokens_per_second_p50: float
    latency_ms_p50: float
    prompt_tokens_p50: float
    completion_tokens_p50: float

    @classmethod
    def from_runs(cls, name: str, results: list[CompletionResult]) -> SuiteResult:
        ttfts = [r.ttft_s * 1000 for r in results if r.ttft_s is not None]
        tps = [r.tokens_per_second for r in results if r.tokens_per_second]
        totals = [r.total_s * 1000 for r in results]

        def p50(values: list[float]) -> float:
            return round(statistics.median(values), 1) if values else 0.0

        def p90(values: list[float]) -> float:
            # Nearest-rank: simpler and more predictable than interpolating
            # quantiles on the small sample sizes a manual benchmark produces.
            if not values:
                return 0.0
            ordered = sorted(values)
            index = max(math.ceil(0.9 * len(ordered)) - 1, 0)
            return round(ordered[index], 1)

        return cls(
            name=name,
            runs=len(results),
            ttft_ms_p50=p50(ttfts),
            ttft_ms_p90=p90(ttfts),
            tokens_per_second_p50=p50([float(v) for v in tps]),
            latency_ms_p50=p50(totals),
            prompt_tokens_p50=p50([float(r.prompt_tokens or 0) for r in results]),
            completion_tokens_p50=p50([float(r.completion_tokens or 0) for r in results]),
        )


@dataclass
class BenchmarkReport:
    """The full result of one `llmops bench` invocation."""

    model: str
    base_url: str
    runs_per_prompt: int
    warmup_requests: int
    suites: list[SuiteResult] = field(default_factory=list)
    peak_gpu_memory_mib: int = 0
    gpu_memory_total_mib: int = 0
    peak_gpu_utilization_pct: int = 0
    host: str = ""
    python: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def run_benchmark(config: RunConfig, client: InferenceClient | None = None) -> BenchmarkReport:
    """Execute every suite in `config` and return the aggregate report."""
    client = client or InferenceClient(config.base_url, config.model)
    report = BenchmarkReport(
        model=config.model,
        base_url=config.base_url,
        runs_per_prompt=config.runs,
        warmup_requests=config.warmup,
        host=f"{platform.system()} {platform.machine()}",
        python=platform.python_version(),
    )

    warmup_prompt = config.suites[0].prompts[0]
    with GpuSampler() as sampler:
        for _ in range(config.warmup):
            client.complete(warmup_prompt, max_tokens=32)

        for suite in config.suites:
            collected: list[CompletionResult] = []
            for _ in range(config.runs):
                for prompt in suite.prompts:
                    collected.append(
                        client.complete(
                            prompt,
                            max_tokens=suite.max_tokens,
                            temperature=suite.temperature,
                        )
                    )
            report.suites.append(SuiteResult.from_runs(suite.name, collected))

    report.peak_gpu_memory_mib = sampler.result.peak_memory_mib
    report.gpu_memory_total_mib = sampler.result.total_memory_mib
    report.peak_gpu_utilization_pct = sampler.result.peak_utilization_pct
    return report
