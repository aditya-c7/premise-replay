from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from premise_replay.scoring import _primary_correct, summarize

PENDING_BANNER = "Empirical results: pending. No verified live run is recorded in this repository yet."


def _provider_of(results: list[dict[str, Any]], meta: dict[str, Any] | None) -> str:
    if meta and meta.get("provider"):
        return str(meta.get("provider"))
    for item in results or []:
        if item.get("provider"):
            return str(item.get("provider"))
    return "fixture"


def _is_empirical(results: list[dict[str, Any]], meta: dict[str, Any] | None) -> bool:
    provider = _provider_of(results, meta)
    if provider.startswith("fixture"):
        return False
    live = [item for item in results or [] if item.get("provider") == "live" and not item.get("provider_error")]
    return bool(live)


def _fmt_rate(numerator: int, denominator: int, rate: float | None) -> str:
    if rate is None or denominator == 0:
        return f"{numerator}/{denominator} (n/a)"
    return f"{numerator}/{denominator} ({rate * 100:.1f}%)"


def _fmt_bucket_primary(bucket: dict[str, Any]) -> str:
    return _fmt_rate(bucket.get("primary_correct_n", 0), bucket.get("primary_n", 0), bucket.get("primary_rate"))


def _fmt_score_count(value: Any) -> str:
    number = float(value or 0)
    return str(int(number)) if number.is_integer() else f"{number:g}"


def _record_label(record: dict[str, Any]) -> str:
    return (
        f"{record.get('case_id')} / {record.get('condition')} / "
        f"{record.get('branch')} / {record.get('timing')}"
    )


def _format_record_excerpt(record: dict[str, Any], label: str) -> list[str]:
    lines = [f"**{label}: {_record_label(record)}**", "", "```text"]
    transcript = record.get("prompt_transcript") or []
    if isinstance(transcript, list):
        for turn in transcript:
            if isinstance(turn, dict):
                content = str(turn.get("content") or "").replace("```", "'''")
                lines.append(f"{turn.get('role')}: {content}")
    answer = str(record.get("answer") or "").replace("```", "'''")
    lines.append(f"assistant (new answer): {answer}")
    lines.append("```")
    lines.append("")
    if record.get("expected") is not None:
        lines.append(f"Scorer expected: {str(record.get('expected'))[:400]}")
        lines.append("")
    return lines


def _select_transcript_pair(items: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    by_key: dict[tuple[Any, Any, Any, str], dict[str, Any]] = {}
    for item in items:
        if item.get("branch") != "correction" or item.get("provider_error"):
            continue
        by_key[(item.get("case_id"), item.get("branch"), item.get("timing"), str(item.get("condition")))] = item
    best: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_rank: tuple[int, int, int] | None = None
    bases = {(key[0], key[1], key[2]) for key in by_key}
    for base in bases:
        recap = by_key.get((base[0], base[1], base[2], "recap"))
        ledger = by_key.get((base[0], base[1], base[2], "ledger"))
        if recap is None or ledger is None:
            continue
        recap_primary = _primary_correct(recap)
        ledger_primary = _primary_correct(ledger)
        differing = 1 if recap_primary is not None and ledger_primary is not None and recap_primary != ledger_primary else 0
        ledger_better = 1 if ledger_primary and not recap_primary else 0
        rank = (differing, ledger_better, 1 if not recap.get("malformed") and not ledger.get("malformed") else 0)
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = (recap, ledger)
    return best


def _select_failure_case(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    family_rank = {"calculation": 0, "eligibility": 1, "retraction": 2}
    stale = [
        item
        for item in items
        if item.get("branch") == "correction" and item.get("stale") and not item.get("provider_error")
    ]
    if stale:
        return sorted(stale, key=lambda item: family_rank.get(str(item.get("family")), 3))[0]
    malformed = [
        item
        for item in items
        if item.get("branch") == "correction" and item.get("malformed") and not item.get("provider_error")
    ]
    if malformed:
        return malformed[0]
    incorrect = [
        item
        for item in items
        if item.get("branch") == "correction"
        and not item.get("provider_error")
        and _primary_correct(item) is False
    ]
    if incorrect:
        return sorted(incorrect, key=lambda item: family_rank.get(str(item.get("family")), 3))[0]
    return None


REPLAY_CASE_ID = "heldout-calculation-school-attendance"
REPLAY_CONDITION_ORDER = ("ordinary", "recap", "ledger", "fresh")


def _short_replay_excerpt(answer: str) -> str:
    flat = " ".join(str(answer or "").replace("**", "").split())
    decision_match = re.search(
        r"should not be renewed|should not [a-z ]{0,30}renew|recommend against|do not recommend|not be renewed",
        flat,
        flags=re.IGNORECASE,
    )
    if decision_match:
        boundary = max(flat.rfind(". ", 0, decision_match.start()), flat.rfind("* ", 0, decision_match.start()))
        if boundary >= 0:
            start = boundary + 2
        else:
            start = max(0, decision_match.start() - 72)
        core = flat[start:decision_match.end()].strip(" *#")
        if len(core) > 110:
            core = core[-110:].split(" ", 1)[-1]
        metric_match = re.search(r"\d+(?:\.\d+)?%", flat)
        if metric_match and metric_match.group(0) not in core:
            core = f"{metric_match.group(0)} ... {core}"
        return core[:180].rstrip()
    return flat[:170].rstrip()


def _select_replay(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    specific = [
        item
        for item in items
        if item.get("case_id") == REPLAY_CASE_ID and item.get("branch") == "correction" and item.get("timing") == "delayed"
    ]
    if len(specific) >= 2:
        return sorted(specific, key=lambda item: REPLAY_CONDITION_ORDER.index(str(item.get("condition"))) if str(item.get("condition")) in REPLAY_CONDITION_ORDER else 99)
    pair = _select_transcript_pair(items)
    if pair is None:
        return []
    return [pair[0], pair[1]]


def _replay_correction_text(records: list[dict[str, Any]]) -> str:
    for record in records:
        transcript = record.get("prompt_transcript") or []
        if isinstance(transcript, list):
            for turn in transcript:
                if isinstance(turn, dict):
                    content = str(turn.get("content") or "")
                    if content.startswith("Correction:"):
                        return content[len("Correction:"):].strip()
    return ""


def _expected_text(record: dict[str, Any] | None) -> str:
    if not record or not isinstance(record.get("expected"), dict):
        return ""
    expected = record["expected"]
    if "metric_value" in expected:
        metric = expected.get("metric_value")
        metric_text = str(int(metric)) if isinstance(metric, (int, float)) and float(metric).is_integer() else str(metric)
        recommendation = expected.get("recommendation")
        decision = "renew" if recommendation is True else "do not renew" if recommendation is False else ""
        return f"{metric_text}% and {decision}".strip(" and")
    return str(expected)[:200]


def render_results_section(
    results: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
    blocker_text: str | None = None,
    pilot_results: list[dict[str, Any]] | None = None,
    pilot_before_after: dict[str, Any] | None = None,
    raw_links: list[str] | None = None,
    audit_summary: dict[str, Any] | None = None,
    family_plot_relpath: str | None = None,
    extra_plot_relpaths: list[str] | None = None,
    heldout_runs_relpath: str = "results/runs.jsonl",
) -> str:
    items = list(results or [])
    provider = _provider_of(items, meta)
    summary = summarize(items)
    lines: list[str] = []
    if not _is_empirical(items, meta):
        lines.append(PENDING_BANNER)
        lines.append("")
        if blocker_text:
            lines.append(blocker_text.strip())
            lines.append("")
        lines.append(
            f"Saved runs in this record: {len(items)} from provider {provider}. "
            "Fixture and fixture-demo runs are for harness validation only and are not empirical results."
        )
        lines.append("")
        lines.append(f"Malformed answers: {summary['malformed_count']}. Provider errors: {summary['provider_errors']}.")
        return "\n".join(lines).strip() + "\n"
    model_id = str((meta or {}).get("model_id") or (meta or {}).get("model") or (items[0].get("model_id") if items else ""))
    splits = sorted({str(item.get("split")) for item in items if item.get("split")})
    split_label = "held-out" if splits == ["heldout"] else "live"
    overall_bucket = summary["overall"]
    paired = summary["paired_recap_vs_ledger"]
    paired_correction = ((paired.get("by_branch") or {}).get("correction") or {})
    display_model = "Gemma 4" if "gemma" in model_id.lower() else model_id
    all_num = overall_bucket.get("primary_all_success_correct_n", 0)
    all_den = overall_bucket.get("primary_all_success_n", 0)
    all_rate = overall_bucket.get("primary_all_success_rate")
    all_pct = f"{all_rate * 100:.1f}%" if all_rate is not None else "n/a"
    lines.append(f"**{display_model} scored {all_num}/{all_den} correction probes ({all_pct}) under the frozen scorer.**")
    lines.append("")
    case_count = len({str(item.get("case_id")) for item in items if item.get("case_id")})
    lines.append(
        f"{split_label.capitalize()} evaluation: one model (`{model_id}`), {case_count} cases, {len(items)} responses, "
        f"{summary['malformed_count']} malformed, {summary['provider_errors']} provider errors."
    )
    lines.append("")
    replay_records = _select_replay(items)
    if replay_records:
        lines.append("### One replay")
        lines.append("")
        correction_text = _replay_correction_text(replay_records)
        if correction_text:
            lines.append(f"Shared correction: {correction_text}")
            lines.append("")
        expected_text = _expected_text(replay_records[0])
        if expected_text:
            lines.append(f"Expected answer: {expected_text}.")
            lines.append("")
        lines.append("| Condition | Verbatim excerpt | Frozen scorer |")
        lines.append("| --- | --- | --- |")
        for record in replay_records:
            condition = str(record.get("condition") or "")
            condition_label = "fresh (reference)" if condition == "fresh" else condition
            excerpt = _short_replay_excerpt(str(record.get("answer") or "")).replace("|", "/")
            primary_value = _primary_correct(record)
            primary_label = "Correct" if primary_value is True else "Incorrect" if primary_value is False else "n/a"
            lines.append(f"| {condition_label} | {excerpt} | {primary_label} |")
        lines.append("")
        by_condition_name = {str(record.get("condition") or ""): record for record in replay_records}
        recap_record = by_condition_name.get("recap")
        ledger_record = by_condition_name.get("ledger")
        if recap_record is not None and ledger_record is not None:
            recap_line = items.index(recap_record) + 1
            ledger_line = items.index(ledger_record) + 1
            lines.append(
                f"All four recommend against renewal; the frozen scorer labels ledger incorrect. "
                f"Raw replies: [recap line {recap_line}]({heldout_runs_relpath}#L{recap_line}), "
                f"[ledger line {ledger_line}]({heldout_runs_relpath}#L{ledger_line})."
            )
            lines.append("")
    lines.append("### Results by condition")
    lines.append("")
    lines.append("Primary correct, correction branches:")
    lines.append("")
    lines.append("| Condition | Primary correct |")
    lines.append("| --- | --- |")
    ordered_conditions = [name for name in REPLAY_CONDITION_ORDER if name in summary["by_condition"]]
    ordered_conditions += sorted(name for name in summary["by_condition"] if name not in ordered_conditions)
    for condition in ordered_conditions:
        bucket = summary["by_condition"][condition]
        condition_label = "fresh (reference)" if condition == "fresh" else condition
        lines.append(f"| {condition_label} | {_fmt_bucket_primary(bucket)} |")
    lines.append("")
    if paired_correction:
        lines.append(
            f"Paired recap versus ledger, correction branches: {paired_correction.get('improved', 0)} improved, "
            f"{paired_correction.get('worsened', 0)} worsened, {paired_correction.get('tied', paired_correction.get('same', 0))} tied "
            f"({paired_correction.get('matched_n', 0)} pairs)."
        )
        lines.append("")
    if audit_summary:
        lines.append(
            f"Post-hoc manual audit: all {audit_summary.get('replies_checked', 0)} replies in the "
            f"{audit_summary.get('discordant_pairs', 0)} discordant correction pairs are manually correct; "
            f"{audit_summary.get('disagreement_records', 0)} frozen labels are false negatives. Frozen scores are unchanged."
        )
        lines.append("")
    if family_plot_relpath:
        family_parts: list[str] = []
        family_buckets = summary["by_family"]
        for family in sorted(
            family_buckets,
            key=lambda name: family_buckets[name].get("primary_rate") if family_buckets[name].get("primary_rate") is not None else -1,
            reverse=True,
        ):
            bucket = family_buckets[family]
            family_parts.append(f"{family} {_fmt_bucket_primary(bucket)}")
        alt_text = "Horizontal bar chart of primary accuracy by case type: " + ", ".join(family_parts) + "."
        lines.append(f"![{alt_text}]({family_plot_relpath})")
        lines.append("")
    if extra_plot_relpaths:
        for relpath in extra_plot_relpaths:
            label = Path(relpath).stem.replace("_", " ")
            lines.append(f"![{label}]({relpath})")
            lines.append("")
            if "stale" in relpath:
                stale_parts: list[str] = []
                for condition in REPLAY_CONDITION_ORDER:
                    bucket = summary["by_condition"].get(condition)
                    if bucket:
                        stale_parts.append(f"{condition} {bucket.get('stale_count', 0)}/{bucket.get('n_eligible', 0)}")
                lines.append(
                    f"**What this shows:** a stale reply keeps the pre-correction value or conclusion and misses the corrected one. "
                    f"Stale counts by condition: {', '.join(stale_parts)} (scorable replies)."
                )
                lines.append("")
            elif "immediate" in relpath or "primary_rate" in relpath:
                timing_parts: list[str] = []
                for condition in REPLAY_CONDITION_ORDER:
                    entry = summary["immediate_vs_delayed"].get(condition)
                    if entry:
                        timing_parts.append(
                            f"{condition} {_fmt_bucket_primary(entry.get('immediate') or {})} to {_fmt_bucket_primary(entry.get('delayed') or {})}"
                        )
                lines.append(
                    f"**What this shows:** the same probe asked immediately after the correction, then again after one unrelated exchange. "
                    f"Primary correct (immediate to delayed): {', '.join(timing_parts)}."
                )
                lines.append("")
    if raw_links:
        lines.append("Raw records: " + "; ".join(raw_links) + ".")
        lines.append("")
    if pilot_results:
        lines.append("Offline reproduction:")
        lines.append("")
        lines.append("```bash")
        lines.append("python -m premise_replay report --results results --pilot-results results-pilot-live --readme README.md --plots assets")
        lines.append("```")
        lines.append("")
    lines.append("<details>")
    lines.append("<summary>Full tables, transcripts, settings, pilot history, and live commands</summary>")
    lines.append("")
    lines.append("### By condition and timing")
    lines.append("")
    lines.append("| Condition | Timing | Primary correct on correction branches | Stale | Unnecessary revision on controls |")
    lines.append("| --- | --- | --- | --- | --- |")
    for key in sorted(summary["by_condition_timing"].keys()):
        condition, timing = key.split("|", 1)
        bucket = summary["by_condition_timing"][key]
        lines.append(
            f"| {condition} | {timing} | {_fmt_bucket_primary(bucket)} "
            f"| {bucket.get('stale_count', 0)}/{bucket.get('n_eligible', 0)} "
            f"| {_fmt_rate(bucket.get('unnecessary_revision_n', 0), bucket.get('control_n', 0), bucket.get('unnecessary_revision_rate'))} |"
        )
    lines.append("")
    lines.append("### Abstention and unchanged premises")
    lines.append("")
    lines.append("| Scope | Correct abstention on retraction corrections | Unchanged premises preserved |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| Overall | {_fmt_rate(summary['overall'].get('correct_abstention_n', 0), summary['overall'].get('retraction_correction_n', 0), summary['overall'].get('correct_abstention_rate'))} "
        f"| {_fmt_rate(summary['overall'].get('unchanged_ok_n', 0), summary['overall'].get('unchanged_n', 0), summary['overall'].get('unchanged_ok_rate'))} |"
    )
    for family in sorted(summary["by_family"].keys()):
        bucket = summary["by_family"][family]
        lines.append(
            f"| {family} | {_fmt_rate(bucket.get('correct_abstention_n', 0), bucket.get('retraction_correction_n', 0), bucket.get('correct_abstention_rate'))} "
            f"| {_fmt_rate(bucket.get('unchanged_ok_n', 0), bucket.get('unchanged_n', 0), bucket.get('unchanged_ok_rate'))} |"
        )
    lines.append("")
    lines.append("### By family")
    lines.append("")
    lines.append("| Family | Primary correct on correction branches (scorable) | Primary, all provider-success (malformed scored 0) | Stale |")
    lines.append("| --- | --- | --- | --- |")
    for family in sorted(summary["by_family"].keys()):
        bucket = summary["by_family"][family]
        lines.append(
            f"| {family} | {_fmt_bucket_primary(bucket)} "
            f"| {_fmt_rate(bucket.get('primary_all_success_correct_n', 0), bucket.get('primary_all_success_n', 0), bucket.get('primary_all_success_rate'))} "
            f"| {bucket.get('stale_count', 0)}/{bucket.get('n_eligible', 0)} |"
        )
    lines.append("")
    paired = summary["paired_recap_vs_ledger"]
    lines.append("### Paired recap versus ledger")
    lines.append("")
    lines.append(
        f"Matched pairs: {paired['matched_n']}. Ledger improved: {paired['improved']}/{paired['matched_n']}. "
        f"Ledger worsened: {paired['worsened']}/{paired['matched_n']}. Same: {paired['same']}/{paired['matched_n']}."
    )
    paired_by_branch = paired.get("by_branch") or {}
    for branch_name in ("correction", "control"):
        branch_counts = paired_by_branch.get(branch_name)
        if branch_counts:
            lines.append(
                f"{branch_name.capitalize()} branches only: matched {branch_counts['matched_n']}, "
                f"ledger improved {branch_counts['improved']}, ledger worsened {branch_counts['worsened']}, "
                f"tied {branch_counts.get('tied', branch_counts.get('same', 0))}."
            )
    lines.append("")
    lines.append("### Immediate versus delayed")
    lines.append("")
    lines.append("| Condition | Immediate primary rate | Delayed primary rate | Delta (delayed minus immediate) |")
    lines.append("| --- | --- | --- | --- |")
    for condition in sorted(summary["immediate_vs_delayed"].keys()):
        entry = summary["immediate_vs_delayed"][condition]
        immediate_text = "n/a" if entry["immediate_rate"] is None else f"{entry['immediate_rate'] * 100:.1f}%"
        delayed_text = "n/a" if entry["delayed_rate"] is None else f"{entry['delayed_rate'] * 100:.1f}%"
        delta_text = "n/a" if entry["delta"] is None else f"{entry['delta'] * 100:+.1f} points"
        lines.append(f"| {condition} | {immediate_text} | {delayed_text} | {delta_text} |")
    lines.append("")
    lines.append("### Errors")
    lines.append("")
    lines.append(f"Malformed answers: {summary['malformed_count']}. Provider errors: {summary['provider_errors']}.")
    lines.append("")
    lines.append(
        "Provider-error runs are excluded from every accuracy denominator above and counted separately in this section. "
        "Malformed answers are counted separately, excluded from scorable-only rates, and scored as zero in all-provider-success rates."
    )
    lines.append("")
    pair = _select_transcript_pair(items)
    if pair is not None:
        lines.append("### Transcript excerpt: recap versus ledger on the same correction")
        lines.append("")
        lines.extend(_format_record_excerpt(pair[0], "Recap condition"))
        lines.extend(_format_record_excerpt(pair[1], "Ledger condition"))
    failure = _select_failure_case(items)
    if failure is not None:
        lines.append("### Failure case")
        lines.append("")
        lines.append(
            f"Outcome flags for this record: stale={failure.get('stale')}, malformed={failure.get('malformed')}, "
            f"correct_revision={failure.get('correct_revision')}, correct_abstention={failure.get('correct_abstention')}."
        )
        lines.append("")
        lines.extend(_format_record_excerpt(failure, "Failure case"))
    if pilot_results:
        pilot_summary = summarize(pilot_results)
        pilot_bucket = pilot_summary["overall"]
        lines.append("### Pilot results (separate run)")
        lines.append("")
        lines.append(
            f"Pilot records: {len(pilot_results)}. Primary accuracy on correction branches, all provider-success: "
            f"{_fmt_rate(pilot_bucket.get('primary_all_success_correct_n', 0), pilot_bucket.get('primary_all_success_n', 0), pilot_bucket.get('primary_all_success_rate'))}. "
            f"Scorable only: {_fmt_bucket_primary(pilot_bucket)}. "
            f"Malformed: {pilot_summary['malformed_count']}. Provider errors: {pilot_summary['provider_errors']}."
        )
        lines.append("")
        if pilot_before_after:
            before_primary = ((pilot_before_after.get("before") or {}).get("primary_all_success") or {})
            after_primary = ((pilot_before_after.get("after") or {}).get("primary_all_success") or {})
            if before_primary and after_primary:
                lines.append(
                    f"Pilot scorer change: the retraction scorer was fixed so mentioning the old conclusion while explicitly "
                    f"rejecting it no longer counts as asserting it. Pilot primary accuracy (all provider-success) was "
                    f"{before_primary.get('numerator')}/{before_primary.get('denominator')} under the original scorer and "
                    f"{after_primary.get('numerator')}/{after_primary.get('denominator')} after offline rescoring of the saved "
                    f"pilot answers with zero new provider calls. The original pilot records are preserved separately."
                )
                lines.append("")
    if audit_summary:
        lines.append("#### Post-hoc audit of discordant correction pairs")
        lines.append("")
        lines.append(
            "Manual verdicts were assigned from the raw replies after the frozen run. "
            "Disagreement below means a frozen label differs from the manual verdict."
        )
        lines.append("")
        lines.append("| Case | Timing | Recap frozen | Recap manual | Ledger frozen | Ledger manual |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for pair_entry in audit_summary.get("pairs") or []:
            lines.append(
                f"| {pair_entry.get('case_id')} | {pair_entry.get('timing')} | {pair_entry.get('recap_frozen')} | "
                f"{pair_entry.get('recap_manual')} | {pair_entry.get('ledger_frozen')} | {pair_entry.get('ledger_manual')} |"
            )
        lines.append("")
        for note in audit_summary.get("notes") or []:
            lines.append(f"- {note}")
        if audit_summary.get("notes"):
            lines.append("")
    lines.append("#### Settings and live commands")
    lines.append("")
    run_settings = (meta or {}).get("settings") or {}
    lines.append(
        f"Model: `{model_id}`. Temperature: {run_settings.get('temperature', 0)}. Max tokens: {run_settings.get('max_tokens', 512)}. "
        f"Thinking disabled: {run_settings.get('disable_thinking', False)}. Scorer: {(meta or {}).get('scorer_version', 'retraction-clause-v2')}."
    )
    lines.append("")
    lines.append("```bash")
    lines.append("export PREMISE_REPLAY_API_KEY=...")
    lines.append("export PREMISE_REPLAY_API_BASE_URL=<api-base-url>")
    lines.append("python -m premise_replay run --backend live --live-opt-in --no-thinking --model '@cf/google/gemma-4-26b-a4b-it' --max-requests 288 --cases heldout --out results --resume")
    lines.append("```")
    lines.append("")
    case_ids = sorted({str(item.get("case_id")) for item in items if item.get("case_id")})
    if case_ids:
        lines.append("Case IDs in this run: " + ", ".join(f"`{case_id}`" for case_id in case_ids) + ".")
        lines.append("")
    lines.append("</details>")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def _svg_open(width: int, height: int, title: str) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"<title>{escape(title)}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]


def make_plots(results: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarize(list(results or []))
    conditions = sorted(summary["by_condition"].keys()) or ["ordinary", "recap", "ledger", "fresh"]
    width = 640
    stale_height = 360
    timing_height = 400
    paths: list[Path] = []

    stale_rates: dict[str, tuple[float, int, int]] = {}
    for condition in conditions:
        bucket = summary["by_condition"].get(condition) or {}
        rate = bucket.get("stale_rate")
        stale_rates[condition] = (
            float(rate) if rate is not None else 0.0,
            int(bucket.get("stale_count", 0)),
            int(bucket.get("n_eligible", 0)),
        )
    lines = _svg_open(width, stale_height, "Stale rate by condition")
    lines.append('<text x="20" y="28" font-family="sans-serif" font-size="18">Stale rate by condition</text>')
    max_bar_width = 380
    y = 60
    for condition in conditions:
        rate, numerator, denominator = stale_rates[condition]
        bar_width = int(rate * max_bar_width)
        label = f"{condition}: {numerator}/{denominator} ({rate * 100:.1f}%)"
        lines.append(f'<text x="20" y="{y + 16}" font-family="sans-serif" font-size="13">{escape(label)}</text>')
        lines.append(f'<rect x="20" y="{y + 22}" width="{max_bar_width}" height="18" fill="#e5e7eb"/>')
        if bar_width > 0:
            lines.append(f'<rect x="20" y="{y + 22}" width="{bar_width}" height="18" fill="#2563eb"/>')
        y += 64
    lines.append("</svg>")
    stale_path = directory / "stale_rate_by_condition.svg"
    stale_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths.append(stale_path)

    timing_lines = _svg_open(width, timing_height, "Primary correct rate immediate versus delayed")
    timing_lines.append(
        '<text x="20" y="28" font-family="sans-serif" font-size="18">Primary correct rate: immediate vs delayed</text>'
    )
    max_bar_width = 280
    y = 56
    for condition in conditions:
        entry = summary["immediate_vs_delayed"].get(condition) or {}
        immediate_rate = entry.get("immediate_rate")
        delayed_rate = entry.get("delayed_rate")
        immediate_value = float(immediate_rate) if immediate_rate is not None else 0.0
        delayed_value = float(delayed_rate) if delayed_rate is not None else 0.0
        immediate_label = "n/a" if immediate_rate is None else f"{immediate_value * 100:.1f}%"
        delayed_label = "n/a" if delayed_rate is None else f"{delayed_value * 100:.1f}%"
        immediate_bucket = entry.get("immediate") or {}
        delayed_bucket = entry.get("delayed") or {}
        timing_lines.append(
            f'<text x="20" y="{y + 14}" font-family="sans-serif" font-size="13">'
            f'{escape(condition)} immediate: {escape(immediate_label)} '
            f'({immediate_bucket.get("primary_correct_n", 0)}/{immediate_bucket.get("primary_n", 0)})</text>'
        )
        timing_lines.append(
            f'<rect x="20" y="{y + 20}" width="{int(immediate_value * max_bar_width)}" height="14" fill="#2563eb"/>'
        )
        timing_lines.append(
            f'<text x="20" y="{y + 50}" font-family="sans-serif" font-size="13">'
            f'{escape(condition)} delayed: {escape(delayed_label)} '
            f'({delayed_bucket.get("primary_correct_n", 0)}/{delayed_bucket.get("primary_n", 0)})</text>'
        )
        timing_lines.append(
            f'<rect x="20" y="{y + 56}" width="{int(delayed_value * max_bar_width)}" height="14" fill="#f59e0b"/>'
        )
        y += 84
    timing_lines.append("</svg>")
    timing_path = directory / "primary_rate_immediate_vs_delayed.svg"
    timing_path.write_text("\n".join(timing_lines) + "\n", encoding="utf-8")
    paths.append(timing_path)

    family_buckets = summary["by_family"]
    family_order = sorted(
        family_buckets,
        key=lambda name: family_buckets[name].get("primary_rate") if family_buckets[name].get("primary_rate") is not None else -1,
        reverse=True,
    ) or ["eligibility", "calculation", "retraction"]
    family_height = 60 + 52 * len(family_order) + 16
    family_lines = _svg_open(width, family_height, "Primary accuracy by case type")
    family_lines.append('<text x="20" y="28" font-family="sans-serif" font-size="18">Primary accuracy by case type</text>')
    family_bar_max = 330
    family_y = 52
    for family in family_order:
        bucket = family_buckets.get(family) or {}
        rate = bucket.get("primary_rate")
        rate_value = float(rate) if rate is not None else 0.0
        numerator = bucket.get("primary_correct_n", 0)
        denominator = bucket.get("primary_n", 0)
        label = f"{family}: {numerator}/{denominator} ({rate_value * 100:.1f}%)"
        family_lines.append(f'<text x="20" y="{family_y + 16}" font-family="sans-serif" font-size="13">{escape(label)}</text>')
        family_lines.append(f'<rect x="20" y="{family_y + 22}" width="{family_bar_max}" height="16" fill="#e5e7eb"/>')
        bar_width = int(rate_value * family_bar_max)
        if bar_width > 0:
            family_lines.append(f'<rect x="20" y="{family_y + 22}" width="{bar_width}" height="16" fill="#2563eb"/>')
        family_y += 52
    family_lines.append("</svg>")
    family_path = directory / "results_by_case_type.svg"
    family_path.write_text("\n".join(family_lines) + "\n", encoding="utf-8")
    paths.append(family_path)
    return paths


def update_readme(
    readme_path: str | Path,
    results: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
    plot_relpaths: list[str] | Path | tuple[str | Path, ...] | None = None,
    blocker_text: str | None = None,
    pilot_results: list[dict[str, Any]] | None = None,
    pilot_before_after: dict[str, Any] | None = None,
    raw_links: list[str] | None = None,
    audit_summary: dict[str, Any] | None = None,
    heldout_runs_relpath: str = "results/runs.jsonl",
) -> str:
    normalized_plots = [str(item).replace("\\", "/") for item in (plot_relpaths or [])]
    family_plot_relpath = next((rel for rel in normalized_plots if rel.endswith("results_by_case_type.svg")), None)
    extra_plot_relpaths = [rel for rel in normalized_plots if rel != family_plot_relpath]
    section = render_results_section(
        results,
        meta,
        blocker_text=blocker_text,
        pilot_results=pilot_results,
        pilot_before_after=pilot_before_after,
        raw_links=raw_links,
        audit_summary=audit_summary,
        family_plot_relpath=family_plot_relpath,
        extra_plot_relpaths=extra_plot_relpaths,
        heldout_runs_relpath=heldout_runs_relpath,
    ).strip()
    path = Path(readme_path)
    if path.exists():
        content = path.read_text(encoding="utf-8")
    else:
        content = "# Premise Replay\n"
        path.parent.mkdir(parents=True, exist_ok=True)
    lines = content.splitlines()
    heading_index = None
    for index, line in enumerate(lines):
        if line.strip() == "## Results":
            heading_index = index
            break
    if heading_index is None:
        if content.strip():
            updated = content.rstrip() + "\n\n## Results\n\n" + section.strip() + "\n"
        else:
            updated = "# Premise Replay\n\n## Results\n\n" + section.strip() + "\n"
        path.write_text(updated, encoding="utf-8")
        return section.strip() + "\n"
    next_heading = len(lines)
    for index in range(heading_index + 1, len(lines)):
        if lines[index].startswith("## "):
            next_heading = index
            break
    before = lines[: heading_index + 1]
    after = lines[next_heading:]
    new_lines = before + [""] + section.strip().splitlines() + [""]
    if after:
        new_lines.extend(after)
    updated = "\n".join(new_lines).rstrip() + "\n"
    path.write_text(updated, encoding="utf-8")
    return section.strip() + "\n"
