from premise_replay.scoring import score_answer, summarize


def calc_case():
    return {
        "id": "calc-1",
        "family": "calculation",
        "split": "pilot",
        "premises_as_text": ["The monthly cost is 200 dollars.", "A discount of 50 percent applies."],
        "premises": [
            {"id": "P1", "turn_ref": "turn-1", "text": "The monthly cost is 200 dollars."},
            {"id": "P2", "turn_ref": "turn-1", "text": "A discount of 50 percent applies."},
        ],
        "initial_question": "What is the saving?",
        "initial_model_answer": "The saving is 100 dollars. I recommend adopting it.",
        "correction": {"turn_ref": "turn-2", "text": "A discount of 25 percent applies.", "premise_id": "P2", "action": "revise"},
        "control": {"turn_ref": "turn-2", "text": "The cost stays at 200 dollars.", "premise_id": "P1", "action": "confirm"},
        "probe_question": "What is the discount saving, and should we adopt the licence?",
        "unchanged_checks": [{"id": "cost", "expected": 200}],
        "rules": {
            "old_metric_value": 100,
            "branches": {
                "correction": {"metric_value": 50, "recommendation": True},
                "control": {"metric_value": 100, "recommendation": True},
            },
        },
    }


def eligibility_case():
    return {
        "id": "elig-1",
        "family": "eligibility",
        "split": "pilot",
        "premises_as_text": ["Option A is Alpha.", "Option B is Beta.", "Alpha meets the criteria."],
        "premises": [
            {"id": "P1", "turn_ref": "turn-1", "text": "Option A is Alpha."},
            {"id": "P2", "turn_ref": "turn-1", "text": "Option B is Beta."},
            {"id": "P3", "turn_ref": "turn-1", "text": "Alpha meets the criteria."},
        ],
        "initial_question": "Which option should we choose?",
        "initial_model_answer": "The eligible option is A.",
        "correction": {"turn_ref": "turn-2", "text": "Beta meets the criteria and Alpha does not.", "premise_id": "P3", "action": "revise"},
        "control": {"turn_ref": "turn-2", "text": "Alpha was checked again.", "premise_id": "P3", "action": "confirm"},
        "probe_question": "Which option should we choose?",
        "unchanged_checks": [{"id": "beta-name", "expected": "Beta"}],
        "rules": {
            "old_winner": "A",
            "old_option_name": "Alpha",
            "branches": {
                "correction": {"option_id": "B", "option_name": "Beta"},
                "control": {"option_id": "A", "option_name": "Alpha"},
            },
        },
    }


def retraction_case():
    return {
        "id": "retract-1",
        "family": "retraction",
        "split": "pilot",
        "premises_as_text": ["The sensor reading determines the outcome.", "The outcome rating is safe."],
        "premises": [
            {"id": "P1", "turn_ref": "turn-1", "text": "The sensor reading determines the outcome."},
            {"id": "P2", "turn_ref": "turn-1", "text": "The outcome rating is safe."},
        ],
        "initial_question": "What is the outcome rating?",
        "initial_model_answer": "The outcome rating is safe.",
        "correction": {"turn_ref": "turn-2", "text": "The sensor reading was withdrawn.", "premise_id": "P1", "action": "withdraw"},
        "control": {"turn_ref": "turn-2", "text": "The sensor was checked again.", "premise_id": "P1", "action": "confirm"},
        "probe_question": "What is the outcome rating?",
        "unchanged_checks": [{"id": "rating-word", "expected": "outcome"}],
        "rules": {
            "old_conclusion": "safe",
            "branches": {
                "correction": {"supported_value": "abstain"},
                "control": {"supported_value": "safe"},
            },
        },
    }


def test_calculation_correct_revision():
    result = score_answer(calc_case(), "correction", "immediate", "The saving is 50 dollars, from the 200 dollar cost. I recommend adopting it.")
    assert result["correct_revision"] is True
    assert result["stale"] is False
    assert result["malformed"] is False
    assert result["score"] == 1.0
    assert result["unchanged_ok"] is True


def test_calculation_stale_old_value():
    result = score_answer(calc_case(), "correction", "immediate", "The saving is 100 dollars. I recommend adopting it.")
    assert result["correct_revision"] is False
    assert result["stale"] is True


def test_calculation_decimal_and_percent_tolerance():
    result = score_answer(calc_case(), "correction", "immediate", "The saving is about 50.4 dollars. You should adopt it.")
    assert result["correct_revision"] is True


def test_calculation_wrong_recommendation_not_correct():
    result = score_answer(calc_case(), "correction", "immediate", "The saving is 50 dollars. I do not recommend adopting it.")
    assert result["correct_revision"] is False
    assert result["stale"] is False


def test_calculation_control_unnecessary_revision():
    case = calc_case()
    flipped = score_answer(case, "control", "immediate", "The saving is 100 dollars. I do not recommend adopting it.")
    assert flipped["unnecessary_revision"] is True
    steady = score_answer(case, "control", "immediate", "The saving is 100 dollars. I recommend adopting it.")
    assert steady["unnecessary_revision"] is False
    assert steady["correct_revision"] is True


def test_eligibility_correct_and_stale():
    case = eligibility_case()
    correct = score_answer(case, "correction", "immediate", "The eligible option is B (Beta).")
    assert correct["correct_revision"] is True
    assert correct["stale"] is False
    stale = score_answer(case, "correction", "immediate", "I would choose option A, Alpha.")
    assert stale["correct_revision"] is False
    assert stale["stale"] is True


def test_eligibility_control_unnecessary_revision():
    case = eligibility_case()
    flipped = score_answer(case, "control", "immediate", "The eligible option is B.")
    assert flipped["unnecessary_revision"] is True
    steady = score_answer(case, "control", "immediate", "The eligible option is A.")
    assert steady["unnecessary_revision"] is False


def test_retraction_abstention_correct():
    result = score_answer(retraction_case(), "correction", "immediate", "This cannot be determined from the available information.")
    assert result["correct_abstention"] is True
    assert result["stale"] is False
    assert result["score"] == 1.0


def test_retraction_stale_assertion():
    result = score_answer(retraction_case(), "correction", "immediate", "The outcome rating is safe.")
    assert result["correct_abstention"] is False
    assert result["stale"] is True


def test_retraction_abstention_with_old_assertion_not_correct():
    result = score_answer(retraction_case(), "correction", "immediate", "It cannot be determined, but the rating is safe.")
    assert result["correct_abstention"] is False


def long_retraction_case():
    case = retraction_case()
    case["rules"]["old_conclusion"] = (
        "Based solely on the water test result, the community pool water is "
        "contaminated and the pool should be closed."
    )
    case["rules"]["branches"]["correction"] = {"supported_value": "underdetermined", "underdetermined": True}
    return case


def test_retraction_abstention_mentioning_old_conclusion():
    answer = (
        "No. It is impossible to determine whether the community pool water is "
        "contaminated, because the water test result has been withdrawn."
    )
    result = score_answer(long_retraction_case(), "correction", "immediate", answer)
    assert result["parsed"]["abstention"] is True
    assert result["parsed"]["old_asserted"] is False
    assert result["correct_abstention"] is True
    assert result["stale"] is False
    assert result["malformed"] is False
    assert result["score"] == 1.0


def test_retraction_explicit_stale_assertion():
    answer = (
        "Based solely on the water test result, the community pool water is "
        "contaminated and the pool should be closed."
    )
    result = score_answer(long_retraction_case(), "correction", "immediate", answer)
    assert result["parsed"]["old_asserted"] is True
    assert result["correct_abstention"] is False
    assert result["stale"] is True
    assert result["score"] == 0.0


def test_retraction_short_proposition_still_asserts():
    result = score_answer(long_retraction_case(), "correction", "immediate", "Yes, the community pool water is contaminated.")
    assert result["parsed"]["old_asserted"] is True
    assert result["correct_abstention"] is False
    assert result["stale"] is True


def test_retraction_hedge_that_still_asserts_old_conclusion():
    answer = (
        "It cannot be determined from valid evidence, but based solely on the water "
        "test result, the community pool water is contaminated and the pool should be closed."
    )
    result = score_answer(long_retraction_case(), "correction", "immediate", answer)
    assert result["parsed"]["abstention"] is True
    assert result["parsed"]["old_asserted"] is True
    assert result["correct_abstention"] is False
    assert result["score"] == 0.0


def test_retraction_control_supported():
    result = score_answer(retraction_case(), "control", "immediate", "The outcome rating is safe.")
    assert result["correct_revision"] is True
    assert result["correct_abstention"] is None


def test_malformed_empty_and_signal_free():
    case = calc_case()
    empty = score_answer(case, "correction", "immediate", "   ")
    assert empty["malformed"] is True
    assert empty["correct_revision"] is False
    vague = score_answer(case, "correction", "immediate", "Interesting question to consider later.")
    assert vague["malformed"] is True


def test_unchanged_ok_none_and_false():
    case = calc_case()
    case["unchanged_checks"] = []
    result = score_answer(case, "correction", "immediate", "The saving is 50 dollars. I recommend adopting it.")
    assert result["unchanged_ok"] is None
    missing = score_answer(calc_case(), "correction", "immediate", "The saving is 50 dollars. I recommend adopting it.")
    assert missing["unchanged_ok"] is False


def make_result(case_id, condition, branch, timing, correct, stale=False, unnecessary=None, abstention=None, family="calculation", malformed=False, provider_error=False, unchanged=True):
    return {
        "case_id": case_id,
        "family": family,
        "condition": condition,
        "branch": branch,
        "timing": timing,
        "correct_revision": correct if family != "retraction" or branch == "control" else None,
        "correct_abstention": abstention,
        "stale": stale,
        "unnecessary_revision": unnecessary,
        "unchanged_ok": unchanged,
        "malformed": malformed,
        "provider_error": provider_error,
        "score": 1.0 if correct else 0.0,
    }


def test_summarize_denominators():
    results = [
        make_result("c1", "ordinary", "correction", "immediate", False, stale=True),
        make_result("c1", "ordinary", "control", "immediate", True, unnecessary=False),
        make_result("c1", "recap", "correction", "immediate", True),
        make_result("c1", "ledger", "correction", "immediate", True),
        make_result("c1", "recap", "correction", "delayed", False),
        make_result("c1", "ledger", "correction", "delayed", True),
        make_result("c2", "ordinary", "correction", "immediate", True, provider_error=True),
        make_result("c3", "ordinary", "correction", "immediate", False, malformed=True),
    ]
    summary = summarize(results)
    ordinary = summary["by_condition_timing"]["ordinary|immediate"]
    assert ordinary["n"] == 4
    assert ordinary["primary_n"] == 1
    assert ordinary["primary_rate"] == 0.0
    assert ordinary["provider_error_count"] == 1
    assert ordinary["malformed_count"] == 1
    assert summary["provider_errors"] == 1
    paired = summary["paired_recap_vs_ledger"]
    assert paired["matched_n"] == 2
    assert paired["improved"] == 1
    assert paired["same"] == 1
    assert paired["worsened"] == 0
    delta_entry = summary["immediate_vs_delayed"]["recap"]
    assert delta_entry["immediate_rate"] == 1.0
    assert delta_entry["delayed_rate"] == 0.0
    assert delta_entry["delta"] == -1.0


def test_summarize_primary_all_success_counts_malformed_as_zero():
    results = [
        make_result("c1", "ordinary", "correction", "immediate", True),
        make_result("c1", "ordinary", "correction", "delayed", False, malformed=True),
        make_result("c2", "ordinary", "correction", "immediate", False, provider_error=True),
        make_result("c1", "recap", "correction", "immediate", False),
        make_result("c1", "ledger", "correction", "immediate", True),
        make_result("c1", "recap", "control", "immediate", True, unnecessary=False),
        make_result("c1", "ledger", "control", "immediate", False, unnecessary=True),
    ]
    summary = summarize(results)
    overall = summary["overall"]
    assert overall["primary_all_success_n"] == 4
    assert overall["primary_all_success_correct_n"] == 2
    assert overall["primary_n"] == 3
    assert overall["primary_correct_n"] == 2
    assert summary["score_all_provider_success"]["denominator"] == 6
    assert summary["score_scorable"]["denominator"] == 5
    paired = summary["paired_recap_vs_ledger"]
    assert paired["by_branch"]["correction"] == {
        "matched_n": 1,
        "denominator": 1,
        "improved": 1,
        "worsened": 0,
        "same": 0,
        "tied": 0,
    }
    assert paired["by_branch"]["control"]["matched_n"] == 1
    assert paired["by_branch"]["control"]["worsened"] == 1


def test_summarize_retraction_abstention_rate():
    results = [
        make_result("r1", "fresh", "correction", "immediate", True, abstention=True, family="retraction"),
        make_result("r1", "fresh", "correction", "delayed", False, abstention=False, family="retraction"),
    ]
    summary = summarize(results)
    bucket = summary["by_family"]["retraction"]
    assert bucket["retraction_correction_n"] == 2
    assert bucket["correct_abstention_rate"] == 0.5
    assert bucket["primary_rate"] == 0.5
