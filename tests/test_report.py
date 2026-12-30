from pathlib import Path
import xml.etree.ElementTree as ET

from premise_replay.report import PENDING_BANNER, make_plots, render_results_section, update_readme


def live_results():
    rows = []
    data = [
        ("ordinary", "correction", "immediate", True, True),
        ("ordinary", "correction", "delayed", False, True),
        ("ordinary", "control", "immediate", True, False),
        ("recap", "correction", "immediate", False, False),
        ("ledger", "correction", "immediate", True, False),
        ("recap", "correction", "delayed", False, False),
        ("ledger", "correction", "delayed", True, False),
    ]
    for index, (condition, branch, timing, correct, stale) in enumerate(data):
        rows.append(
            {
                "case_id": f"case-{timing}",
                "family": "calculation",
                "condition": condition,
                "branch": branch,
                "timing": timing,
                "correct_revision": correct if not (branch == "correction") or True else correct,
                "correct_abstention": None,
                "stale": stale,
                "unnecessary_revision": False if branch == "control" else None,
                "unchanged_ok": True,
                "malformed": False,
                "provider_error": False,
                "provider": "live",
                "model_id": "test-model",
            }
        )
    return rows


def test_pending_banner_for_fixture_meta():
    results = []
    for row in live_results():
        copied = dict(row)
        copied["provider"] = "fixture-demo"
        results.append(copied)
    section = render_results_section(results, {"provider": "fixture-demo", "model_id": "fixture-demo"})
    assert PENDING_BANNER in section
    assert "not empirical" in section


def test_pending_banner_with_blocker_text():
    section = render_results_section([], {"provider": "fixture"}, blocker_text="Blocker: API access is not available.")
    assert PENDING_BANNER in section
    assert "Blocker: API access is not available." in section


def test_live_section_tables_and_denominators():
    section = render_results_section(live_results(), {"provider": "live", "model_id": "test-model"})
    assert PENDING_BANNER not in section
    assert "By condition and timing" in section
    assert "ordinary" in section
    assert "1/1" in section or "0/1" in section
    assert "Paired recap versus ledger" in section
    assert "Matched pairs: 2" in section
    assert "Ledger improved: 2/2" in section
    assert "Immediate versus delayed" in section
    assert "By family" in section
    assert "calculation" in section
    assert "Malformed answers: 0" in section
    assert "Provider errors: 0" in section


def test_live_section_accuracy_pilot_and_transcripts():
    pilot_rows = live_results()
    section = render_results_section(
        live_results(),
        {"provider": "live", "model_id": "test-model"},
        pilot_results=pilot_rows,
        pilot_before_after={
            "before": {"primary_all_success": {"numerator": 1, "denominator": 4}},
            "after": {"primary_all_success": {"numerator": 3, "denominator": 4}},
        },
        raw_links=["[Held-out live records](results/runs.jsonl)"],
    )
    assert "all provider-success responses with malformed scored as zero" in section
    assert "scorable responses only" in section
    assert "Correction branches only" in section
    assert "Control branches only" in section
    assert "Transcript excerpt: recap versus ledger" in section
    assert "Failure case" in section
    assert "Pilot results (separate run)" in section
    assert "1/4" in section
    assert "3/4" in section
    assert "[Held-out live records](results/runs.jsonl)" in section
    assert "\u2014" not in section


def test_make_plots_valid_svg_with_labels(tmp_path):
    paths = make_plots(live_results(), tmp_path / "assets")
    assert len(paths) == 2
    for path in paths:
        assert Path(path).exists()
        tree = ET.parse(path)
        root = tree.getroot()
        assert root.tag.endswith("svg")
        text = Path(path).read_text(encoding="utf-8")
        assert "ordinary" in text
        assert "%" in text


def test_update_readme_idempotent_and_replaces_old_results(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\n## Results\n\nOld stale text.\n\n## Next\n\nKeep this.\n", encoding="utf-8")
    results = live_results()
    meta = {"provider": "live", "model_id": "test-model"}
    plots = make_plots(results, tmp_path / "assets")
    relpaths = ["assets/stale_rate_by_condition.svg"]
    update_readme(readme, results, meta, plot_relpaths=relpaths)
    first = readme.read_text(encoding="utf-8")
    assert "Old stale text." not in first
    assert "Keep this." in first
    assert "## Results" in first
    assert "assets/stale_rate_by_condition.svg" in first
    update_readme(readme, results, meta, plot_relpaths=relpaths)
    second = readme.read_text(encoding="utf-8")
    assert first == second
    assert plots


def test_update_readme_creates_skeleton(tmp_path):
    readme = tmp_path / "README.md"
    section = update_readme(readme, [], {"provider": "fixture"})
    content = readme.read_text(encoding="utf-8")
    assert "## Results" in content
    assert PENDING_BANNER in content
    assert PENDING_BANNER in section
