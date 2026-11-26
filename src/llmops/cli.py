"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .bench import run_benchmark
from .client import InferenceClient, ServerError
from .config import load_config
from .report import load, save, to_comparison, to_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmops",
        description="Benchmark and compare self-hosted LLM inference servers.",
    )
    parser.add_argument("--version", action="version", version=f"llmops {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("bench", help="run a benchmark from a YAML config")
    bench.add_argument("--config", required=True, help="path to a YAML run config")
    bench.add_argument("--base-url", help="override the config's base_url")
    bench.add_argument("--runs", type=int, help="override the config's run count")
    bench.add_argument("--out", default="results", help="directory for JSON and markdown output")
    bench.add_argument("--json", action="store_true", help="print only the JSON report")

    compare = sub.add_parser("compare", help="compare saved JSON reports")
    compare.add_argument("reports", nargs="+", help="one or more report JSON files")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "bench":
        try:
            config = load_config(args.config)
        except (OSError, ValueError) as exc:
            print(f"config error: {exc}", file=sys.stderr)
            return 2

        if args.base_url:
            config = type(config)(**{**config.__dict__, "base_url": args.base_url})
        if args.runs:
            config = type(config)(**{**config.__dict__, "runs": args.runs})

        try:
            report = run_benchmark(config, InferenceClient(config.base_url, config.model))
        except ServerError as exc:
            print(f"benchmark failed: {exc}", file=sys.stderr)
            return 1

        json_path, md_path = save(report, args.out)
        if args.json:
            print(json_path.read_text(encoding="utf-8"))
        else:
            print(to_markdown(report))
            print(f"\nwrote {json_path}\nwrote {md_path}")
        return 0

    reports = {}
    for path in args.reports:
        stem = Path(path).stem
        reports[stem] = load(path)
    print(to_comparison(reports))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
