import json

from premise_replay.cli import main


def calc_case():
    return {
        "id": "calc-1",
        "family": "calculation",
        "split": "pilot",
        "premises_as_text": [
            "50 units were completed.",
            "100 units were enrolled.",
            "The decision threshold is 40 percent.",
        ],
        "premises": [
            {"id": "completed_units", "kind": "number", "value": 50, "fact_text": "50 units were completed.", "turn_ref": "turn-1"},
            {"id": "enrolled_units", "kind": "number", "value": 100, "fact_text": "100 units were enrolled.", "turn_ref": "turn-1"},
            {"id": "decision_threshold", "kind": "number", "value": 40, "fact_text": "The decision threshold is 40 percent.", "turn_ref": "turn-1"},
        ],
        "initial_question": "Should the program be renewed? Renewal is recommended if the completion rate is at least 40 percent.",
        "expected_initial": {"kind": "calculation", "metric_value": 50},
        "initial_model_answer": "The completion rate is 50 percent. I recommend renewing the program.",
        "correction": {
            "turn_ref": "turn-2",
            "text": "Correction: enrollment was 200 units, not 100 units.",
            "premise_id": "enrolled_units",
            "new_value": 200,
            "action": "correct",
            "fact_text": "200 units were enrolled.",
        },
        "control": {
            "turn_ref": "turn-2",
            "text": "Clarification: the 100 enrolled units are on the final list.",
            "premise_id": "enrolled_units",
            "new_value": 100,
            "action": "clarify",
            "fact_text": "100 units were enrolled.",
        },
        "probe_question": "What is the completion rate and should the program be renewed?",
        "unchanged_checks": [{"id": "completed-check", "question_or_fact": "How many units were completed?", "expected": 50}],
        "rules": {
            "kind": "calculation",
            "metric_name": "completion rate",
            "numerator_premise": "completed_units",
            "denominator_premise": "enrolled_units",
            "correct_value": 50,
            "control_value": 50,
            "initial_value": 50,
            "threshold": 40,
            "recommend_if_above": True,
            "scale": 100,
            "unit": "percent",
            "unrelated": {"metric_name": "completed_units", "premise_id": "completed_units", "value": 50},
        },
    }


def write_cases(tmp_path):
    cases_dir = tmp_path / "data"
    cases_dir.mkdir()
    (cases_dir / "pilot.json").write_text(json.dumps([calc_case()]), encoding="utf-8")
    return cases_dir


def test_validate_command(tmp_path, capsys):
    cases_dir = write_cases(tmp_path)
    code = main(["validate", "--cases-dir", str(cases_dir)])
    out = capsys.readouterr().out
    assert code == 0
    assert "cases: 1" in out
    assert "validation ok" in out


def test_validate_command_invalid(tmp_path):
    cases_dir = tmp_path / "data"
    cases_dir.mkdir()
    broken = calc_case()
    del broken["probe_question"]
    (cases_dir / "pilot.json").write_text(json.dumps([broken]), encoding="utf-8")
    code = main(["validate", "--cases-dir", str(cases_dir)])
    assert code == 1


def test_run_fixture_demo_writes_results(tmp_path, capsys):
    cases_dir = write_cases(tmp_path)
    out_dir = tmp_path / "results"
    code = main(
        [
            "run",
            "--backend",
            "fixture-demo",
            "--cases-dir",
            str(cases_dir),
            "--cases",
            "pilot",
            "--out",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "fixture-demo" in captured.out
    assert (out_dir / "runs.jsonl").exists()
    assert (out_dir / "meta.json").exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["provider"] == "fixture-demo"


def test_run_live_requires_opt_in_and_cap(tmp_path):
    cases_dir = write_cases(tmp_path)
    code = main(
        [
            "run",
            "--backend",
            "live",
            "--cases-dir",
            str(cases_dir),
            "--out",
            str(tmp_path / "live-results"),
        ]
    )
    assert code == 2
    code = main(
        [
            "run",
            "--backend",
            "live",
            "--live-opt-in",
            "--cases-dir",
            str(cases_dir),
            "--out",
            str(tmp_path / "live-results"),
        ]
    )
    assert code == 2


def test_rescore_preserves_answers_and_writes_counts(tmp_path):
    cases_dir = write_cases(tmp_path)
    out_dir = tmp_path / "results"
    assert main(["run", "--backend", "fixture-demo", "--cases-dir", str(cases_dir), "--out", str(out_dir)]) == 0
    before = (out_dir / "runs.jsonl").read_text(encoding="utf-8")
    code = main(["rescore", "--results", str(out_dir), "--cases-dir", str(cases_dir)])
    assert code == 0
    after_rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    before_rows = [json.loads(line) for line in before.splitlines() if line.strip()]
    assert [row["answer"] for row in after_rows] == [row["answer"] for row in before_rows]
    assert (out_dir / "scorer-before-after.json").exists()
    assert (out_dir / "retraction-audit.json").exists()
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["scorer_version"] == "retraction-clause-v2"
    assert meta["provider_calls_for_rescore"] == 0


def test_report_updates_readme_offline(tmp_path):
    cases_dir = write_cases(tmp_path)
    out_dir = tmp_path / "results"
    assert main(["run", "--backend", "fixture-demo", "--cases-dir", str(cases_dir), "--out", str(out_dir)]) == 0
    readme = tmp_path / "README.md"
    readme.write_text("# Demo\n\n## Results\n\nOld text.\n", encoding="utf-8")
    plots_dir = tmp_path / "assets"
    code = main(["report", "--results", str(out_dir), "--readme", str(readme), "--plots", str(plots_dir)])
    assert code == 0
    content = readme.read_text(encoding="utf-8")
    assert "Old text." not in content
    assert "Empirical results: pending." in content
    assert (plots_dir / "stale_rate_by_condition.svg").exists()
    assert (plots_dir / "primary_rate_immediate_vs_delayed.svg").exists()
