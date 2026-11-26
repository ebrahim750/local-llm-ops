"""Model/run configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PromptSuite:
    """A named set of prompts plus the generation budget used for each."""

    name: str
    prompts: list[str]
    max_tokens: int = 256
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if not self.prompts:
            raise ValueError(f"prompt suite {self.name!r} has no prompts")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")


@dataclass(frozen=True)
class RunConfig:
    """Everything needed to reproduce a benchmark run."""

    model: str
    base_url: str = "http://127.0.0.1:8080"
    runs: int = 3
    warmup: int = 1
    suites: list[PromptSuite] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.runs < 1:
            raise ValueError("runs must be >= 1")
        if self.warmup < 0:
            raise ValueError("warmup cannot be negative")


def load_config(path: str | Path) -> RunConfig:
    """Parse a YAML file into a RunConfig.

    Expected shape::

        model: qwen3-8b-q4_k_m
        base_url: http://127.0.0.1:8080
        runs: 3
        warmup: 1
        suites:
          - name: short
            max_tokens: 128
            prompts: ["..."]
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "model" not in raw:
        raise ValueError(f"{path}: 'model' is required")

    suites = [
        PromptSuite(
            name=entry.get("name", f"suite-{index}"),
            prompts=list(entry.get("prompts") or []),
            max_tokens=int(entry.get("max_tokens", 256)),
            temperature=float(entry.get("temperature", 0.0)),
        )
        for index, entry in enumerate(raw.get("suites") or [])
    ]
    if not suites:
        raise ValueError(f"{path}: at least one prompt suite is required")

    return RunConfig(
        model=str(raw["model"]),
        base_url=str(raw.get("base_url", "http://127.0.0.1:8080")),
        runs=int(raw.get("runs", 3)),
        warmup=int(raw.get("warmup", 1)),
        suites=suites,
    )
