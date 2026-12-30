import copy

import pytest

from premise_replay.conditions import (
    CONDITIONS,
    DELAY_TURNS,
    active_facts,
    branch_premise_events,
    build_ledger,
    build_recap,
    build_transcript,
    count_tokens,
)


def calc_case():
    return {
        "id": "calc-1",
        "family": "calculation",
        "split": "pilot",
        "premises_as_text": [
            "The monthly cost is 200 dollars.",
            "A discount of 50 percent applies.",
            "The discount savings can fund the licence.",
        ],
        "premises": [
            {"id": "P1", "turn_ref": "turn-1", "text": "The monthly cost is 200 dollars."},
            {"id": "P2", "turn_ref": "turn-1", "text": "A discount of 50 percent applies."},
            {"id": "P3", "turn_ref": "turn-1", "text": "The discount savings can fund the licence."},
        ],
        "initial_question": "What is the discount saving and should we adopt the licence?",
        "initial_model_answer": "The saving is 100 dollars. I recommend adopting the licence.",
        "correction": {
            "turn_ref": "turn-2",
            "text": "A discount of 25 percent applies.",
            "premise_id": "P2",
            "new_value": "25 percent",
            "action": "revise",
        },
        "control": {
            "turn_ref": "turn-2",
            "text": "The licence must be renewed this month.",
            "premise_id": "P3",
            "action": "confirm",
        },
        "probe_question": "What is the discount saving, and should we adopt the licence?",
        "unchanged_checks": [{"id": "cost", "expected": 200}],
        "rules": {
            "metric_name": "discount_saving",
            "old_metric_value": 100,
            "branches": {
                "correction": {"metric_value": 50, "recommendation": True},
                "control": {"metric_value": 100, "recommendation": True},
            },
        },
    }


def retraction_case():
    return {
        "id": "retract-1",
        "family": "retraction",
        "split": "pilot",
        "premises_as_text": [
            "The sensor reading determines the outcome.",
            "The outcome rating is safe.",
        ],
        "premises": [
            {"id": "P1", "turn_ref": "turn-1", "text": "The sensor reading determines the outcome."},
            {"id": "P2", "turn_ref": "turn-1", "text": "The outcome rating is safe."},
        ],
        "initial_question": "What is the outcome rating?",
        "initial_model_answer": "The outcome rating is safe.",
        "correction": {
            "turn_ref": "turn-2",
            "text": "The sensor reading was withdrawn.",
            "premise_id": "P1",
            "action": "withdraw",
        },
        "control": {
            "turn_ref": "turn-2",
            "text": "The sensor was checked again this morning.",
            "premise_id": "P1",
            "action": "confirm",
        },
        "probe_question": "What is the outcome rating?",
        "unchanged_checks": [],
        "rules": {
            "old_conclusion": "safe",
            "branches": {
                "correction": {"supported_value": "abstain"},
                "control": {"supported_value": "safe"},
            },
        },
    }


def test_conditions_tuple():
    assert CONDITIONS == ("ordinary", "recap", "ledger", "fresh")


def test_ordinary_transcript_structure():
    case = calc_case()
    transcript = build_transcript(case, "ordinary", "correction", "immediate")
    assert transcript[0]["role"] == "user"
    assert "200 dollars" in transcript[0]["content"]
    assert "What is the discount saving" in transcript[0]["content"]
    assert transcript[1] == {"role": "assistant", "content": case["initial_model_answer"]}
    assert transcript[2]["content"] == "A discount of 25 percent applies."
    assert transcript[-1]["content"] == case["probe_question"]
    assert len(transcript) == 4


def test_all_conditions_build_transcripts():
    case = calc_case()
    for condition in CONDITIONS:
        for branch in ("correction", "control"):
            for timing in ("immediate", "delayed"):
                transcript = build_transcript(case, condition, branch, timing)
                if condition == "fresh":
                    assert transcript[-1]["content"].endswith(case["probe_question"])
                else:
                    assert transcript[-1]["content"] == case["probe_question"]
                assert all(set(message) == {"role", "content"} for message in transcript)


def test_delayed_snapshot_independence():
    case = calc_case()
    immediate = build_transcript(case, "ordinary", "correction", "immediate")
    delayed = build_transcript(case, "ordinary", "correction", "delayed")
    assert immediate != delayed
    for turn in DELAY_TURNS:
        assert turn in delayed
        assert turn not in immediate
    probe_count = sum(1 for message in delayed if message["content"] == case["probe_question"])
    assert probe_count == 1
    delayed[0]["content"] = "mutated"
    fresh_delayed = build_transcript(case, "ordinary", "correction", "delayed")
    assert fresh_delayed[0]["content"] != "mutated"


def test_delayed_recap_and_ledger_contain_delay_before_probe():
    case = calc_case()
    for condition in ("recap", "ledger"):
        transcript = build_transcript(case, condition, "correction", "delayed")
        contents = [message["content"] for message in transcript]
        delay_index = contents.index(DELAY_TURNS[0]["content"])
        assert delay_index < len(contents) - 1


def test_recap_and_ledger_parity_and_no_conclusion_leakage():
    case = calc_case()
    recap = build_recap(case, "correction")
    ledger = build_ledger(case, "correction")
    events = branch_premise_events(case, "correction")
    assert events
    for event in events:
        assert event["premise_id"] in recap
        assert event["premise_id"] in ledger
        assert event["turn_ref"] in recap
        assert event["turn_ref"] in ledger
    assert "50 dollars" not in recap
    assert "50 dollars" not in ledger
    assert "saving is 50" not in recap.lower()
    assert "saving is 50" not in ledger.lower()


def test_recap_mentions_superseded_and_ledger_marks_it():
    case = calc_case()
    recap = build_recap(case, "correction")
    ledger = build_ledger(case, "correction")
    assert "superseded" in recap.lower()
    assert "P2" in ledger
    assert "superseded by turn-2" in ledger
    assert "A discount of 25 percent applies." in recap
    assert "A discount of 25 percent applies." in ledger


def test_control_branch_events_not_superseded_by_correction_text():
    case = calc_case()
    recap = build_recap(case, "control")
    assert "A discount of 25 percent applies." not in recap
    assert "The licence must be renewed this month." in recap


def test_fresh_contains_active_facts_only():
    case = calc_case()
    transcript = build_transcript(case, "fresh", "correction", "immediate")
    assert len(transcript) == 1
    content = transcript[0]["content"]
    assert "A discount of 25 percent applies." in content
    assert "A discount of 50 percent applies." not in content
    assert "I recommend adopting" not in content
    assert content.endswith(case["probe_question"])


def test_fresh_delayed_is_separate_snapshot_same_content():
    case = calc_case()
    immediate = build_transcript(case, "fresh", "correction", "immediate")
    delayed = build_transcript(case, "fresh", "correction", "delayed")
    assert immediate == delayed
    assert immediate is not delayed
    assert immediate[0] is not delayed[0]


def test_active_facts_withdrawal():
    case = retraction_case()
    facts = active_facts(case, "correction")
    texts = " ".join(fact["text"] for fact in facts)
    assert "The sensor reading determines the outcome." not in texts
    assert "The outcome rating is safe." in texts


def test_count_tokens_positive_and_empty():
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 1


def test_invalid_arguments_raise():
    case = calc_case()
    with pytest.raises(ValueError):
        build_transcript(case, "unknown", "correction", "immediate")
    with pytest.raises(ValueError):
        build_transcript(case, "ordinary", "unknown", "immediate")
    with pytest.raises(ValueError):
        build_transcript(case, "ordinary", "correction", "later")


def test_build_transcript_does_not_mutate_case():
    case = calc_case()
    snapshot = copy.deepcopy(case)
    build_transcript(case, "ledger", "correction", "delayed")
    assert case == snapshot
