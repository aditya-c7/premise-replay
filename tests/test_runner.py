import json

import pytest

from premise_replay.runner import (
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


def correct_answer_for(case, branch):
    if branch == "correction":
        return "The completion rate is 25 percent, and 50 units were completed. I do not recommend renewing it."
    return "The completion rate is 50 percent, and 50 units were completed. I recommend renewing it."


def test_fixture_run_end_to_end_records():
    case = calc_case()
    responses = {}
    for condition in ("ordinary", "recap", "ledger", "fresh"):
        for branch in ("correction", "control"):
            for timing in ("immediate", "delayed"):
                responses[(case["id"], condition, branch, timing)] = correct_answer_for(case, branch)
    backend = FixtureBackend(responses)
    results = run_evaluation([case], backend, conditions=("ordinary", "fresh"), timings=("immediate",))
    assert len(results) == 4
    for record in results:
        assert record["case_id"] == "calc-1"
        assert record["family"] == "calculation"
        assert record["split"] == "pilot"
        assert record["condition"] in ("ordinary", "fresh")
        assert record["branch"] in ("correction", "control")
        assert record["timing"] == "immediate"
        assert record["prompt_transcript"]
        assert record["prompt_tokens"] > 0
        assert record["answer"]
        assert record["model_id"] == "fixture"
        assert record["temperature"] == 0
        assert record["provider"] == "fixture"
        assert record["provider_error"] is False
        assert record["error"] is None
        assert record["correct_revision"] is True
        assert record["malformed"] is False


def test_fixture_missing_response_recorded_as_provider_error():
    backend = FixtureBackend({})
    results = run_evaluation([calc_case()], backend, conditions=("ordinary",), timings=("immediate",))
    assert results[0]["provider_error"] is True
    assert "no fixture response" in results[0]["error"]
    assert results[0]["malformed"] is True


def test_fixture_from_file(tmp_path):
    path = tmp_path / "fixtures.json"
    key = "calc-1|ordinary|correction|immediate"
    path.write_text(json.dumps({key: correct_answer_for(calc_case(), "correction")}), encoding="utf-8")
    backend = FixtureBackend.from_file(path)
    assert backend.respond(case_id="calc-1", condition="ordinary", branch="correction", timing="immediate")


def test_demo_fixtures_are_labelled_and_complete():
    case = calc_case()
    responses = make_demo_fixtures([case])
    assert len(responses) == 16
    backend = DemoBackend([case])
    assert backend.provider == "fixture-demo"
    results = run_evaluation([case], backend, conditions=("ordinary", "ledger"), timings=("immediate",))
    assert all(record["provider"] == "fixture-demo" for record in results)


class FakeLiveBackend:
    provider = "live"
    model_id = "fake-model"
    temperature = 0

    def __init__(self):
        self.calls = 0

    def respond(self, transcript=None, case=None, case_id="", condition="", branch="", timing="", **kwargs):
        self.calls += 1
        return correct_answer_for(case, branch)


def test_live_gate_requires_opt_in():
    backend = FakeLiveBackend()
    with pytest.raises(ProviderError):
        run_evaluation([calc_case()], backend, conditions=("ordinary",), timings=("immediate",), max_requests=5, opt_in=False)
    assert backend.calls == 0


def test_live_gate_requires_cap():
    backend = FakeLiveBackend()
    with pytest.raises(ProviderError):
        run_evaluation([calc_case()], backend, conditions=("ordinary",), timings=("immediate",), max_requests=None, opt_in=True)
    assert backend.calls == 0


def test_live_cap_enforced_during_run():
    backend = FakeLiveBackend()
    with pytest.raises(ProviderError):
        run_evaluation(
            [calc_case()],
            backend,
            conditions=("ordinary", "recap"),
            timings=("immediate", "delayed"),
            max_requests=1,
            opt_in=True,
        )
    assert backend.calls == 1


def test_live_missing_key_raises_without_network(monkeypatch):
    monkeypatch.delenv("PREMISE_REPLAY_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    backend = LiveBackend(model_id="gpt-4o-mini", api_key=None)
    with pytest.raises(ProviderError):
        backend.respond(transcript=[{"role": "user", "content": "hi"}])


def test_save_and_load_roundtrip(tmp_path):
    case = calc_case()
    backend = DemoBackend([case])
    results = run_evaluation([case], backend, conditions=("ordinary",), timings=("immediate",))
    out_dir = tmp_path / "results"
    save_results(results, out_dir)
    loaded, meta = load_results(out_dir)
    assert len(loaded) == len(results)
    assert loaded[0]["case_id"] == "calc-1"
    assert meta["generated_at"] is None
    assert meta["provider"] == "fixture-demo"
    assert (out_dir / "runs.jsonl").exists()
    assert (out_dir / "meta.json").exists()


def test_save_results_generated_at_param(tmp_path):
    save_results([], tmp_path / "empty", meta={"provider": "live", "model_id": "m"}, generated_at="2026-01-01T00:00:00+00:00")
    loaded, meta = load_results(tmp_path / "empty")
    assert loaded == []
    assert meta["generated_at"] == "2026-01-01T00:00:00+00:00"


def test_validate_cases_basic():
    assert validate_cases([calc_case()]) == []
    broken = calc_case()
    del broken["probe_question"]
    errors = validate_cases([broken])
    assert any("probe_question" in error for error in errors)


def test_resume_skips_completed_combinations():
    case = calc_case()
    first_backend = DemoBackend([case])
    first = run_evaluation([case], first_backend, conditions=("ordinary",), timings=("immediate",))
    skip_keys = {
        (record["case_id"], record["condition"], record["branch"], record["timing"]) for record in first
    }
    second_backend = DemoBackend([case])
    resumed = run_evaluation(
        [case],
        second_backend,
        conditions=("ordinary",),
        timings=("immediate",),
        initial_records=first,
        skip_keys=skip_keys,
    )
    assert len(resumed) == len(first)
    assert second_backend.call_count == 0


def test_separate_snapshots_in_run():
    backend = DemoBackend([calc_case()])
    results = run_evaluation([calc_case()], backend, conditions=("ordinary",), timings=("immediate", "delayed"))
    by_timing = {record["timing"]: record for record in results if record["branch"] == "correction"}
    assert by_timing["immediate"]["prompt_transcript"] != by_timing["delayed"]["prompt_transcript"]
