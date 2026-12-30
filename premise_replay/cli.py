from __future__ import annotations

import argparse
import json
import os
import re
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
    rescore_results,
    run_evaluation,
    save_results,
    validate_cases,
)
from premise_replay.scoring import _primary_correct, summarize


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


def _redacted_base_url(url: str) -> str:
    return re.sub(r"/accounts/[^/]+/", "/accounts/<redacted>/", url)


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
        backend = LiveBackend(
            model_id=model_id,
            temperature=0,
            timeout=float(getattr(args, "timeout", 60) or 60),
            disable_thinking=bool(getattr(args, "no_thinking", False)),
        )
        settings = {
            "temperature": 0,
            "max_tokens": getattr(backend, "max_tokens", 512),
            "max_requests": int(max_requests),
            "disable_thinking": backend.disable_thinking,
            "timeout": backend.timeout,
            "max_retries": backend.max_retries,
            "api_base_url": _redacted_base_url(backend.base_url),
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
    out_path = Path(args.out)
    partial_path = out_path / "runs.jsonl.partial"
    initial_records: list[dict[str, Any]] = []
    skip_keys: set[tuple[str, str, str, str]] = set()
    try:
        out_path.mkdir(parents=True, exist_ok=True)
        if bool(getattr(args, "resume", False)) and partial_path.exists():
            loaded_partial = [
                json.loads(line)
                for line in partial_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            seen_keys: set[tuple[str, str, str, str]] = set()
            for record in loaded_partial:
                key = (
                    str(record.get("case_id") or ""),
                    str(record.get("condition") or ""),
                    str(record.get("branch") or ""),
                    str(record.get("timing") or ""),
                )
                if key in seen_keys:
                    print(f"run failed: duplicate checkpoint record {key}", file=sys.stderr)
                    return 2
                seen_keys.add(key)
                if record.get("model_id") not in (None, model_id):
                    print("run failed: checkpoint model does not match requested model", file=sys.stderr)
                    return 2
                if args.cases in ("pilot", "heldout") and record.get("split") not in (None, args.cases):
                    print("run failed: checkpoint split does not match requested split", file=sys.stderr)
                    return 2
            initial_records = [record for record in loaded_partial if not record.get("provider_error")]
            skip_keys = {
                (
                    str(record.get("case_id") or ""),
                    str(record.get("condition") or ""),
                    str(record.get("branch") or ""),
                    str(record.get("timing") or ""),
                )
                for record in initial_records
            }
            partial_path.write_text(
                "".join(json.dumps(record, sort_keys=True) + "\n" for record in initial_records),
                encoding="utf-8",
            )
            print(f"resume: {len(initial_records)} successful checkpoint records kept")
        else:
            partial_path.unlink(missing_ok=True)
    except ValueError as exc:
        print(f"run failed: invalid checkpoint record: {exc}", file=sys.stderr)
        return 2
    except OSError:
        partial_path = out_path / "runs.jsonl.partial"
    counter = {"n": len(initial_records)}
    is_live = args.backend == "live"

    def _checkpoint(record: dict[str, Any]) -> None:
        counter["n"] += 1
        with partial_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if is_live:
            status = "ERROR" if record.get("provider_error") else ("MALFORMED" if record.get("malformed") else "ok")
            print(f"[{counter['n']}] {record.get('case_id')} {record.get('condition')} {record.get('branch')} {record.get('timing')} {status}", flush=True)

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
            record_callback=_checkpoint,
            initial_records=initial_records,
            skip_keys=skip_keys or None,
        )
    except ProviderError as exc:
        print(f"run failed: {exc}", file=sys.stderr)
        if partial_path.exists():
            print(f"partial: {partial_path} ({counter['n']} records)", file=sys.stderr)
        return 2
    provider = str(getattr(backend, "provider", model_id))
    if provider == "fixture-demo":
        model_id = "fixture-demo"
    meta = {
        "provider": provider,
        "scorer_version": "retraction-clause-v2",
        "model_id": model_id,
        "model": model_id,
        "settings": settings,
        "generated_at": generated_at,
        "n": len(results),
    }
    save_results(results, args.out, meta=meta, generated_at=generated_at)
    try:
        partial_path.unlink(missing_ok=True)
    except OSError:
        pass
    summary = summarize(results)
    print(f"runs: {len(results)}")
    print(f"provider: {provider}")
    print(f"model: {model_id}")
    print(f"provider errors: {summary['provider_errors']}")
    print(f"malformed: {summary['malformed_count']}")
    print(f"out: {args.out}")
    return 0


def _primary_counts(results: list[dict[str, Any]]) -> dict[str, Any]:
    all_num = all_den = sc_num = sc_den = 0
    for record in results:
        if record.get("branch") != "correction" or record.get("provider_error"):
            continue
        primary = _primary_correct(record)
        if record.get("malformed"):
            all_den += 1
            continue
        if primary is None:
            continue
        all_den += 1
        sc_den += 1
        if primary:
            all_num += 1
            sc_num += 1
    success = [r for r in results if not r.get("provider_error")]
    scorable = [r for r in success if not r.get("malformed")]
    return {
        "primary_all_success": {"numerator": all_num, "denominator": all_den, "rate": (all_num / all_den if all_den else None)},
        "primary_scorable": {"numerator": sc_num, "denominator": sc_den, "rate": (sc_num / sc_den if sc_den else None)},
        "record_score_all_success": {"numerator": sum(float(r.get("score") or 0) for r in success), "denominator": len(success)},
        "record_score_scorable": {"numerator": sum(float(r.get("score") or 0) for r in scorable), "denominator": len(scorable)},
        "provider_errors": sum(1 for r in results if r.get("provider_error")),
        "malformed": sum(1 for r in results if r.get("malformed")),
        "n": len(results),
    }


def _cmd_rescore(args: argparse.Namespace) -> int:
    results_dir = Path(args.results)
    if not (results_dir / "runs.jsonl").exists():
        print(f"rescore failed: no runs.jsonl in {results_dir}", file=sys.stderr)
        return 1
    try:
        cases = _load_cases_from_dir(args.cases_dir, split="all")
    except Exception as exc:
        print(f"rescore failed: {exc}", file=sys.stderr)
        return 1
    cases_by_id = {str(case.get("id") or case.get("case_id") or ""): case for case in cases}
    verdicts: dict[str, str] = {}
    if getattr(args, "audit_verdicts", None):
        verdicts = {str(k): str(v) for k, v in json.loads(Path(args.audit_verdicts).read_text(encoding="utf-8")).items()}
    results, meta = load_results(results_dir)
    before_counts = _primary_counts(results)
    try:
        rescored, audit = rescore_results(results, cases_by_id, audit_verdicts=verdicts)
    except ProviderError as exc:
        print(f"rescore failed: {exc}", file=sys.stderr)
        return 2
    after_counts = _primary_counts(rescored)
    new_meta = dict(meta)
    new_meta["scorer_version"] = "retraction-clause-v2"
    new_meta["rescored_offline"] = True
    new_meta["provider_calls_for_rescore"] = 0
    save_results(rescored, results_dir, meta=new_meta, generated_at=meta.get("generated_at"))
    (results_dir / "scorer-before-after.json").write_text(
        json.dumps({"before": before_counts, "after": after_counts, "change": "retraction clause assertion and abstention patterns"}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (results_dir / "retraction-audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"runs: {len(rescored)}")
    print(f"primary all-success before: {before_counts['primary_all_success']['numerator']}/{before_counts['primary_all_success']['denominator']}")
    print(f"primary all-success after: {after_counts['primary_all_success']['numerator']}/{after_counts['primary_all_success']['denominator']}")
    print(f"primary scorable before: {before_counts['primary_scorable']['numerator']}/{before_counts['primary_scorable']['denominator']}")
    print(f"primary scorable after: {after_counts['primary_scorable']['numerator']}/{after_counts['primary_scorable']['denominator']}")
    print(f"malformed before: {before_counts['malformed']} after: {after_counts['malformed']}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    results_dir = Path(args.results)
    if not (results_dir / "runs.jsonl").exists():
        print(f"report failed: no runs.jsonl in {results_dir}", file=sys.stderr)
        return 1
    results, meta = load_results(results_dir)
    pilot_results: list[dict[str, Any]] | None = None
    pilot_before_after: dict[str, Any] | None = None
    pilot_dir_value = getattr(args, "pilot_results", None)
    if pilot_dir_value:
        pilot_dir = Path(pilot_dir_value)
        if (pilot_dir / "runs.jsonl").exists():
            pilot_results, _pilot_meta = load_results(pilot_dir)
            before_after_path = pilot_dir / "scorer-before-after.json"
            if before_after_path.exists():
                pilot_before_after = json.loads(before_after_path.read_text(encoding="utf-8"))
    plot_paths = make_plots(results, args.plots)
    readme_path = Path(args.readme)
    plot_relpaths: list[str] = []
    base = readme_path.parent if str(readme_path.parent) else Path(".")

    def _relpath(path_value: str | Path) -> str:
        try:
            return (Path(path_value).resolve().relative_to(base.resolve())).as_posix()
        except Exception:
            return Path(path_value).as_posix()

    for plot_path in plot_paths:
        plot_relpaths.append(_relpath(plot_path))
    raw_links: list[str] = []
    heldout_rel = _relpath(results_dir / "runs.jsonl")
    split_values = {str(item.get("split")) for item in results if item.get("split")}
    records_label = "Held-out records" if split_values == {"heldout"} else "Live records in this report"
    raw_links.append(f"[{records_label}]({heldout_rel})")
    if pilot_dir_value and (Path(pilot_dir_value) / "runs.jsonl").exists():
        pilot_rel = _relpath(Path(pilot_dir_value) / "runs.jsonl")
        raw_links.append(f"[Pilot records]({pilot_rel})")
        original_dir = Path(str(pilot_dir_value) + "-original-scorer") / "runs.jsonl"
        if original_dir.exists():
            raw_links.append(f"[Original pilot records]({_relpath(original_dir)})")
    audit_summary: dict[str, Any] | None = None
    audit_path = results_dir / "posthoc-discordant-audit.json"
    if audit_path.exists():
        audit_summary = json.loads(audit_path.read_text(encoding="utf-8"))
    update_readme(
        readme_path,
        results,
        meta,
        plot_relpaths=plot_relpaths,
        pilot_results=pilot_results,
        pilot_before_after=pilot_before_after,
        raw_links=raw_links,
        audit_summary=audit_summary,
        heldout_runs_relpath=heldout_rel,
    )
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
    run_parser.add_argument(
        "--no-thinking",
        action="store_true",
        default=os.environ.get("PREMISE_REPLAY_NO_THINKING", "").lower() in ("1", "true", "yes"),
        help="send chat_template_kwargs enable_thinking=false",
    )
    run_parser.add_argument("--timeout", type=float, default=60)
    run_parser.add_argument("--resume", action="store_true", help="keep checkpoint records in runs.jsonl.partial and only call missing combinations")
    run_parser.set_defaults(func=_cmd_run)
    rescore_parser = subparsers.add_parser("rescore")
    rescore_parser.add_argument("--results", default="results-pilot-live")
    rescore_parser.add_argument("--cases-dir", default="data")
    rescore_parser.add_argument("--audit-verdicts", default=None)
    rescore_parser.set_defaults(func=_cmd_rescore)
    report_parser = subparsers.add_parser("report")
    report_parser.add_argument("--results", default="results")
    report_parser.add_argument("--readme", default="README.md")
    report_parser.add_argument("--plots", default="assets")
    report_parser.add_argument("--pilot-results", default=None)
    report_parser.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
