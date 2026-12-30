from __future__ import annotations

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


def render_results_section(
    results: list[dict[str, Any]],
    meta: dict[str, Any] | None = None,
    blocker_text: str | None = None,
    pilot_results: list[dict[str, Any]] | None = None,
    pilot_before_after: dict[str, Any] | None = None,
    raw_links: list[str] | None = None,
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
    lines.append(f"Empirical {split_label} results from a live run (provider: live, model: {model_id}, n={len(items)}).")
    lines.append("")
    lines.append(
        f"Primary accuracy on correction branches, all provider-success responses with malformed scored as zero: "
        f"{_fmt_rate(overall_bucket.get('primary_all_success_correct_n', 0), overall_bucket.get('primary_all_success_n', 0), overall_bucket.get('primary_all_success_rate'))}."
    )
    lines.append(
        f"Primary accuracy on correction branches, scorable responses only: {_fmt_bucket_primary(overall_bucket)}."
    )
    score_all = summary.get("score_all_provider_success") or {}
    score_sc = summary.get("score_scorable") or {}
    lines.append(
        f"Mean record score over all provider-success responses: "
        f"{_fmt_score_count(score_all.get('numerator'))}/{score_all.get('denominator', 0)}. "
        f"Over scorable responses only: {_fmt_score_count(score_sc.get('numerator'))}/{score_sc.get('denominator', 0)}."
    )
    lines.append(
        f"Malformed answers within provider-success responses: {summary['malformed_count']}. "
        f"Provider errors (excluded from every accuracy denominator above and counted separately): {summary['provider_errors']}."
    )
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
    if raw_links:
        lines.append("### Raw records and reproduction")
        lines.append("")
        for link in raw_links:
            lines.append(f"- {link}")
        lines.append("- Reproduction commands are listed in the Quick start section of this README.")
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
) -> str:
    section = render_results_section(
        results,
        meta,
        blocker_text=blocker_text,
        pilot_results=pilot_results,
        pilot_before_after=pilot_before_after,
        raw_links=raw_links,
    ).strip()
    if plot_relpaths:
        plot_lines = ["", "Plots:"]
        for item in plot_relpaths:
            rel = str(item).replace("\\", "/")
            label = Path(rel).stem.replace("_", " ")
            plot_lines.append(f"![{label}]({rel})")
        section = section + "\n" + "\n".join(plot_lines)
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
