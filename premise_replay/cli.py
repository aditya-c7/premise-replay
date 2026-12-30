from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from premise_replay.conditions import CONDITIONS, TIMINGS
from premise_replay.report import make_plots, update_readme
from premise_replay.runner import (
    DEMO_LABEL,
    DemoBackend,
    FixtureBackend,
    LiveBackend,
    ProviderError,
    load_results,
    make_demo_fixtures,
    run_evaluation,
    save_results,
    validate_cases,
)
from premise_replay.scoring import summarize


def _load_json_cases(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        cases = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(json.loads(line))
        return cases
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("cases", "data", "items"):
            if isinstance(data.get(key), list):
                return [item for item in data[key] if isinstance(item, dict)]
        return [data]
    return []


def _load_cases_from_dir(cases_dir: str | Path, split: str = "all") -> list[dict[str, Any]]:
    directory = Path(cases_dir)
    if not directory.exists():
        raise FileNotFoundError(f"cases directory not found: {directory}")
    wanted_names: list[str]
    if split == "pilot":
        wanted_names = ["pilot_cases.json", "pilot.json", "pilot.jsonl"]
    elif split == "heldout":
        wanted_names = ["heldout_cases.json", "heldout.json", "heldout.jsonl"]
    else:
        wanted_names = [
            "pilot_cases.json",
            "pilot.json",
            "pilot.jsonl",
            "heldout_cases.json",
            "heldout.json",
            "heldout.jsonl",
        ]
    cases: list[dict[str, Any]] = []
    found = False
    for name in wanted_names:
        candidate = directory / name
        if candidate.exists():
            found = True
            cases.extend(_load_json_cases(candidate))
    if not found:
        try:
            from premise_replay.data import load_cases as data_load_cases
        except Exception:
            data_load_cases = None
        if data_load_cases is not None:
            loaded = None
            for args in ((str(directory),), (directory,), ()):
                try:
                    loaded = data_load_cases(*args)
                    break
                except Exception:
                    continue
            if isinstance(loaded, list):
                return [item for item in loaded if isinstance(item, dict)]
        for candidate in sorted(directory.rglob("*.json")) + sorted(directory.rglob("*.jsonl")):
            if candidate.name in ("meta.json",):
                continue
            found = True
            cases.extend(_load_json_cases(candidate))
    if split in ("pilot", "heldout"):
        filtered = [case for case in cases if case.get("split") == split]
        if filtered or any("split" in case for case in cases):
            return filtered
    return cases


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        cases = _load_cases_from_dir(args.cases_dir, split="all")
    except Exception as exc:
        print(f"validate failed: {exc}", file=sys.stderr)
        return 1
    errors = validate_cases(cases)
    by_family: dict[str, int] = {}
    by_split: dict[str, int] = {}
    for case in cases:
        family = str(case.get("family") or "unknown")
        split = str(case.get("split") or "unknown")
        by_family[family] = by_family.get(family, 0) + 1
        by_split[split] = by_split.get(split, 0) + 1
    print(f"cases: {len(cases)}")
    for family in sorted(by_family):
        print(f"family {family}: {by_family[family]}")
    for split in sorted(by_split):
        print(f"split {split}: {by_split[split]}")
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print("validation ok")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        cases = _load_cases_from_dir(args.cases_dir, split=args.cases)
    except Exception as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 1
    if not cases:
        print("run failed: no cases loaded", file=sys.stderr)
        return 1
    settings: dict[str, Any] = {"temperature": 0}
    backend: Any
    model_id = args.model or "fixture"
    opt_in = False
    max_requests = args.max_requests
    if args.backend == "live":
        if not args.live_opt_in:
            print("live backend requires --live-opt-in", file=sys.stderr)
            return 2
        if max_requests is None or int(max_requests) <= 0:
            print("live backend requires --max-requests with a positive cap", file=sys.stderr)
            return 2
        model_id = args.model or os.environ.get("PREMISE_REPLAY_MODEL") or "gpt-4o-mini"
        backend = LiveBackend(model_id=model_id, temperature=0)
        settings = {
            "temperature": 0,
            "max_tokens": getattr(backend, "max_tokens", 512),
            "max_requests": int(max_requests),
        }
        opt_in = True
    elif args.backend == "fixture-demo":
        backend = DemoBackend(cases)
        model_id = "fixture-demo"
        print(f"warning: {DEMO_LABEL}")
    else:
        fixtures_path: Path | None = Path(args.fixtures) if args.fixtures else None
        if fixtures_path is None:
            for candidate in (Path("fixtures.json"), Path(args.cases_dir) / "fixtures.json", Path("data/fixtures.json")):
                if candidate.exists():
                    fixtures_path = candidate
                    break
        if fixtures_path is not None and fixtures_path.exists():
            backend = FixtureBackend.from_file(fixtures_path)
            model_id = "fixture"
        else:
            backend = DemoBackend(cases)
            model_id = "fixture-demo"
            print(f"warning: no fixtures file found, using {DEMO_LABEL}")
    generated_at = datetime.now(timezone.utc).isoformat()
    try:
        results = run_evaluation(
            cases,
            backend,
            conditions=CONDITIONS,
            timings=TIMINGS,
            max_requests=max_requests,
            model_id=model_id,
            settings=settings,
            opt_in=opt_in,
        )
    except ProviderError as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        return 2
    provider = str(getattr(backend, "provider", model_id))
    if provider == "fixture-demo":
        model_id = "fixture-demo"
    meta = {
        "provider": provider,
        "model_id": model_id,
        "model": model_id,
        "settings": settings,
        "generated_at": generated_at,
        "n": len(results),
    }
    save_results(results, args.out, meta=meta, generated_at=generated_at)
    summary = summarize(results)
    print(f"runs: {len(results)}")
    print(f"provider: {provider}")
    print(f"model: {model_id}")
    print(f"provider errors: {summary['provider_errors']}")
    print(f"malformed: {summary['malformed_count']}")
    print(f"out: {args.out}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results)
    if not (results_dir / "runs.jsonl").exists():
        print(f"report failed: no runs.jsonl in {results_dir}", file=sys.stderr)
        return 1
    results, meta = load_results(results_dir)
    plot_paths = make_plots(results, args.plots)
    readme_path = Path(args.readme)
    plot_relpaths: list[str] = []
    base = readme_path.parent if str(readme_path.parent) else Path(".")
    for plot_path in plot_paths:
        try:
            rel = plot_path.resolve().relative_to(base.resolve())
            plot_relpaths.append(rel.as_posix())
        except Exception:
            plot_relpaths.append(plot_path.as_posix())
    update_readme(readme_path, results, meta, plot_relpaths=plot_relpaths)
    print(f"readme: {readme_path}")
    for plot_path in plot_paths:
        print(f"plot: {plot_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="premise-replay")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--cases-dir", default="data")
    validate_parser.set_defaults(func=_cmd_validate)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--backend", choices=("fixture", "fixture-demo", "live"), default="fixture")
    run_parser.add_argument("--model", default=None)
    run_parser.add_argument("--max-requests", type=int, default=None)
    run_parser.add_argument("--out", default="results")
    run_parser.add_argument("--cases", choices=("pilot", "heldout", "all"), default="all")
    run_parser.add_argument("--cases-dir", default="data")
    run_parser.add_argument("--fixtures", default=None)
    run_parser.add_argument("--live-opt-in", action="store_true")
    run_parser.set_defaults(func=_cmd_run)
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--results", default="results")
    report_parser.add_argument("--readme", default="README.md")
    report_parser.add_argument("--plots", default="assets")
    report_parser.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
