from __future__ import annotations

import pytest

from llmops.config import load_config


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_model_runs_and_suites(tmp_path):
    path = _write(
        tmp_path,
        """
model: test-model
runs: 2
warmup: 0
suites:
  - name: s1
    max_tokens: 64
    prompts: ["hello"]
""",
    )
    config = load_config(path)

    assert config.model == "test-model"
    assert config.runs == 2
    assert config.suites[0].max_tokens == 64
    assert config.base_url == "http://127.0.0.1:8080"


def test_missing_model_is_rejected(tmp_path):
    path = _write(tmp_path, "runs: 1\nsuites:\n  - name: s\n    prompts: [a]\n")
    with pytest.raises(ValueError, match="model"):
        load_config(path)


def test_empty_suite_list_is_rejected(tmp_path):
    path = _write(tmp_path, "model: m\n")
    with pytest.raises(ValueError, match="prompt suite"):
        load_config(path)


def test_suite_without_prompts_is_rejected(tmp_path):
    path = _write(tmp_path, "model: m\nsuites:\n  - name: s\n    prompts: []\n")
    with pytest.raises(ValueError, match="no prompts"):
        load_config(path)
