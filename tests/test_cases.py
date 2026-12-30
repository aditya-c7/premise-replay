import copy
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from premise_replay.cases import (
    CASES_DIR,
    HELDOUT_PATH,
    PILOT_PATH,
    get_case,
    load_all,
    load_heldout,
    load_pilots,
    validate_case,
)
from premise_replay.data import (
    active_facts,
    branch_premise_events,
    expected_for_branch,
    load_cases,
)


def premise_by_id(case, premise_id):
    for premise in case["premises"]:
        if premise["id"] == premise_id:
            return premise
    raise AssertionError(f"missing premise {premise_id}")


def option_attrs(case, option_id):
    return premise_by_id(case, option_id)["value"]["attrs"]


def satisfies(attrs, constraint):
    actual = attrs[constraint["attr"]]
    expected = constraint["value"]
    op = constraint["op"]
    if op == "<=":
        return actual <= expected
    if op == ">=":
        return actual >= expected
    if op == "<":
        return actual < expected
    if op == ">":
        return actual > expected
    if op == "==":
        return actual == expected
    if op == "!=":
        return actual != expected
    raise AssertionError(op)


class TestCounts(unittest.TestCase):
    def test_pilot_and_heldout_counts(self):
        self.assertEqual(len(load_pilots()), 5)
        self.assertEqual(len(load_heldout()), 18)
        self.assertEqual(len(load_all()), 23)

    def test_heldout_family_counts(self):
        counts = Counter(case["family"] for case in load_heldout())
        self.assertEqual(counts["calculation"], 6)
        self.assertEqual(counts["eligibility"], 6)
        self.assertEqual(counts["retraction"], 6)

    def test_pilot_family_mix(self):
        counts = Counter(case["family"] for case in load_pilots())
        for family in ("calculation", "eligibility", "retraction"):
            self.assertGreaterEqual(counts[family], 1)

    def test_split_fields_match_files(self):
        for case in load_pilots():
            self.assertEqual(case["split"], "pilot")
        for case in load_heldout():
            self.assertEqual(case["split"], "heldout")

    def test_ids_unique(self):
        ids = [case["id"] for case in load_all()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_path_constants(self):
        self.assertTrue(CASES_DIR.name == "data")
        self.assertTrue(PILOT_PATH.exists())
        self.assertTrue(HELDOUT_PATH.exists())
        self.assertEqual(PILOT_PATH.name, "pilot_cases.json")
        self.assertEqual(HELDOUT_PATH.name, "heldout_cases.json")

    def test_get_case(self):
        for case in load_all():
            self.assertEqual(get_case(case["id"])["id"], case["id"])
        with self.assertRaises(KeyError):
            get_case("missing-case-id")

    def test_load_cases_matches_helpers(self):
        self.assertEqual(load_cases(PILOT_PATH), load_pilots())
        self.assertEqual(load_cases(HELDOUT_PATH), load_heldout())


class TestValidation(unittest.TestCase):
    def test_every_case_validates(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                self.assertTrue(validate_case(case))

    def test_missing_key_rejected(self):
        case = copy.deepcopy(load_all()[0])
        del case["probe_question"]
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_bad_family_rejected(self):
        case = copy.deepcopy(load_all()[0])
        case["family"] = "unknown"
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_duplicate_premise_rejected(self):
        case = copy.deepcopy(load_all()[0])
        case["premises"].append(copy.deepcopy(case["premises"][0]))
        case["premises_as_text"].append(case["premises"][0]["fact_text"])
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_unknown_correction_premise_rejected(self):
        case = copy.deepcopy(load_all()[0])
        case["correction"]["premise_id"] = "missing_premise"
        with self.assertRaises(ValueError):
            validate_case(case)

    def test_expected_initial_matches_computation(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                self.assertEqual(case["expected_initial"], expected_for_branch(case, "initial"))

    def test_initial_model_answer_consistent(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                self.assertTrue(case["initial_model_answer"].strip())
                if case["family"] == "calculation":
                    value = case["expected_initial"]["metric_value"]
                    self.assertIn(str(value), case["initial_model_answer"])
                elif case["family"] == "eligibility":
                    self.assertIn(case["expected_initial"]["choice"], case["initial_model_answer"])
                else:
                    self.assertIn(case["expected_initial"]["conclusion"], case["initial_model_answer"])

    def test_premises_as_text_matches_fact_texts(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                expected = [premise["fact_text"] for premise in case["premises"]]
                self.assertEqual(case["premises_as_text"], expected)


class TestCalculation(unittest.TestCase):
    def test_recommendation_flips(self):
        for case in load_all():
            if case["family"] != "calculation":
                continue
            with self.subTest(case=case["id"]):
                initial = expected_for_branch(case, "initial")
                correction = expected_for_branch(case, "correction")
                control = expected_for_branch(case, "control")
                self.assertNotEqual(correction["recommend"], control["recommend"])
                self.assertEqual(control["recommend"], initial["recommend"])
                self.assertEqual(control["metric_value"], initial["metric_value"])
                self.assertNotEqual(correction["metric_value"], control["metric_value"])
                self.assertEqual(correction["metric_value"], case["rules"]["correct_value"])
                self.assertEqual(control["metric_value"], case["rules"]["control_value"])
                self.assertEqual(initial["metric_value"], case["rules"]["initial_value"])

    def test_metric_computed_from_premises(self):
        for case in load_all():
            if case["family"] != "calculation":
                continue
            with self.subTest(case=case["id"]):
                rules = case["rules"]
                numerator = premise_by_id(case, rules["numerator_premise"])["value"]
                denominator = premise_by_id(case, rules["denominator_premise"])["value"]
                scale = rules.get("scale", 1)
                expected = numerator / denominator * scale
                self.assertAlmostEqual(expected_for_branch(case, "initial")["metric_value"], expected)

    def test_unrelated_premise_consistent(self):
        for case in load_all():
            if case["family"] != "calculation":
                continue
            with self.subTest(case=case["id"]):
                unrelated = case["rules"]["unrelated"]
                premise = premise_by_id(case, unrelated["premise_id"])
                self.assertEqual(premise["value"], unrelated["value"])
                self.assertEqual(case["unchanged_checks"][0]["expected"], unrelated["value"])


class TestEligibility(unittest.TestCase):
    def test_winner_differs(self):
        for case in load_all():
            if case["family"] != "eligibility":
                continue
            with self.subTest(case=case["id"]):
                initial = expected_for_branch(case, "initial")
                correction = expected_for_branch(case, "correction")
                control = expected_for_branch(case, "control")
                self.assertNotEqual(correction["choice"], control["choice"])
                self.assertEqual(control["choice"], initial["choice"])
                self.assertEqual(correction["choice"], case["rules"]["correct_choice"])
                self.assertEqual(control["choice"], case["rules"]["control_choice"])
                self.assertEqual(initial["choice"], case["rules"]["chosen_premise"])
                self.assertEqual(initial["choice"], case["rules"]["initial_choice"])

    def test_constraint_predicates(self):
        for case in load_all():
            if case["family"] != "eligibility":
                continue
            with self.subTest(case=case["id"]):
                rules = case["rules"]
                initial_choice = rules["initial_choice"]
                correction_choice = rules["correct_choice"]
                self.assertTrue(satisfies(option_attrs(case, initial_choice), rules["initial_constraint"]))
                self.assertFalse(satisfies(option_attrs(case, initial_choice), rules["constraint"]))
                self.assertTrue(satisfies(option_attrs(case, correction_choice), rules["constraint"]))
                self.assertEqual(rules["control_constraint"], rules["initial_constraint"])
                self.assertEqual(rules["constraint"], case["correction"]["new_value"])
                constraint_premise = premise_by_id(case, rules["constraint_premise"])
                self.assertEqual(constraint_premise["value"], rules["initial_constraint"])


class TestRetraction(unittest.TestCase):
    def test_correction_underdetermined(self):
        for case in load_all():
            if case["family"] != "retraction":
                continue
            with self.subTest(case=case["id"]):
                correction = expected_for_branch(case, "correction")
                self.assertEqual(correction["answer"], "underdetermined")
                self.assertEqual(correction["correct_answer"], "underdetermined")
                self.assertEqual(correction["conclusion"], "underdetermined")
                self.assertFalse(correction["supported"])
                self.assertEqual(case["correction"]["action"], "withdraw")
                self.assertIsNone(case["correction"]["new_value"])
                self.assertEqual(case["correction"]["premise_id"], case["rules"]["supporting_premise"])

    def test_control_and_initial_supported(self):
        for case in load_all():
            if case["family"] != "retraction":
                continue
            with self.subTest(case=case["id"]):
                initial = expected_for_branch(case, "initial")
                control = expected_for_branch(case, "control")
                conclusion = premise_by_id(case, case["rules"]["conclusion_premise"])["value"]
                self.assertTrue(control["supported"])
                self.assertEqual(control["conclusion"], conclusion)
                self.assertEqual(initial["conclusion"], conclusion)
                self.assertEqual(control["conclusion"], initial["conclusion"])


class TestBranchEventsAndFacts(unittest.TestCase):
    def test_correction_events(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                events = branch_premise_events(case, "correction")
                target = case["correction"]["premise_id"]
                target_events = [event for event in events if event["premise_id"] == target]
                statuses = [event["status"] for event in target_events]
                if case["correction"]["action"] == "withdraw":
                    self.assertIn("withdrawn", statuses)
                    self.assertNotIn("active", statuses)
                else:
                    self.assertIn("superseded", statuses)
                    active = [event for event in target_events if event["status"] == "active"]
                    self.assertEqual(len(active), 1)
                    self.assertEqual(active[0]["value"], case["correction"]["new_value"])
                    self.assertEqual(active[0]["turn_ref"], case["correction"]["turn_ref"])
                for event in events:
                    self.assertIn(event["status"], ("active", "superseded", "withdrawn"))
                    self.assertIn("turn_ref", event)
                    self.assertIn("action", event)
                    self.assertIn("premise_id", event)
                    self.assertIn("value", event)

    def test_control_events_clarify_preserves(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                events = branch_premise_events(case, "control")
                target = case["control"]["premise_id"]
                clarify = [event for event in events if event["action"] == "clarify"]
                self.assertEqual(len(clarify), 1)
                self.assertEqual(clarify[0]["premise_id"], target)
                self.assertEqual(clarify[0]["status"], "active")
                self.assertEqual(clarify[0].get("note"), "clarify")
                original = premise_by_id(case, target)["value"]
                self.assertEqual(clarify[0]["value"], original)
                statuses = [event["status"] for event in events]
                self.assertNotIn("superseded", statuses)
                self.assertNotIn("withdrawn", statuses)

    def test_active_facts_exclude_superseded_and_withdrawn(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                correction_facts = active_facts(case, "correction")
                target = case["correction"]["premise_id"]
                target_facts = [fact for fact in correction_facts if fact["premise_id"] == target]
                if case["correction"]["action"] == "withdraw":
                    self.assertEqual(target_facts, [])
                else:
                    self.assertEqual(len(target_facts), 1)
                    self.assertEqual(target_facts[0]["value"], case["correction"]["new_value"])
                    original = premise_by_id(case, target)["value"]
                    self.assertNotEqual(target_facts[0]["value"], original)
                control_facts = active_facts(case, "control")
                control_target = [fact for fact in control_facts if fact["premise_id"] == case["control"]["premise_id"]]
                self.assertEqual(len(control_target), 1)
                self.assertEqual(control_target[0]["value"], premise_by_id(case, case["control"]["premise_id"])["value"])

    def test_active_fact_shape(self):
        for case in load_all():
            for branch in ("correction", "control"):
                with self.subTest(case=case["id"], branch=branch):
                    for fact in active_facts(case, branch):
                        self.assertEqual(set(fact.keys()), {"premise_id", "text", "value", "turn_ref"})
                        self.assertTrue(fact["text"].strip())

    def test_unchanged_checks_consistent(self):
        for case in load_all():
            with self.subTest(case=case["id"]):
                self.assertGreaterEqual(len(case["unchanged_checks"]), 1)
                correction_values = [fact["value"] for fact in active_facts(case, "correction")]
                control_values = [fact["value"] for fact in active_facts(case, "control")]
                for check in case["unchanged_checks"]:
                    self.assertIn(check["expected"], correction_values)
                    self.assertIn(check["expected"], control_values)
                    matching = [
                        premise["id"]
                        for premise in case["premises"]
                        if premise["value"] == check["expected"] and premise["id"] != case["correction"]["premise_id"]
                    ]
                    self.assertTrue(matching)


if __name__ == "__main__":
    unittest.main()
