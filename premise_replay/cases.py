from pathlib import Path

from premise_replay.data import load_cases


CASES_DIR = Path(__file__).resolve().parent.parent / "data"
PILOT_PATH = CASES_DIR / "pilot_cases.json"
HELDOUT_PATH = CASES_DIR / "heldout_cases.json"

FAMILIES = ("calculation", "eligibility", "retraction")
SPLITS = ("pilot", "heldout")
REQUIRED_KEYS = (
    "id",
    "family",
    "split",
    "premises_as_text",
    "premises",
    "initial_question",
    "expected_initial",
    "correction",
    "control",
    "probe_question",
    "unchanged_checks",
    "rules",
    "initial_model_answer",
)
OPERATORS = ("<=", ">=", "<", ">", "==", "!=", "in", "not_in")


def load_pilots():
    return load_cases(PILOT_PATH)


def load_heldout():
    return load_cases(HELDOUT_PATH)


def load_all():
    return load_pilots() + load_heldout()


def get_case(case_id):
    for case in load_all():
        if case["id"] == case_id:
            return case
    raise KeyError(f"unknown case id: {case_id!r}")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_text(value, label):
    _require(isinstance(value, str) and value.strip() != "", f"{label} must be a non-empty string")


def _validate_premises(case):
    premises = case["premises"]
    _require(isinstance(premises, list) and len(premises) >= 1, "premises must be a non-empty list")
    seen = set()
    for premise in premises:
        _require(isinstance(premise, dict), "each premise must be a dict")
        for key in ("id", "kind", "value", "fact_text"):
            _require(key in premise, f"premise is missing key: {key}")
        _require_text(premise["id"], "premise id")
        _require_text(premise["kind"], "premise kind")
        _require_text(premise["fact_text"], f"premise {premise['id']} fact_text")
        _require(premise["id"] not in seen, f"duplicate premise id: {premise['id']}")
        seen.add(premise["id"])
    _require(isinstance(case["premises_as_text"], list), "premises_as_text must be a list")
    for item in case["premises_as_text"]:
        _require_text(item, "premises_as_text item")
    expected_texts = [premise["fact_text"] for premise in premises]
    _require(
        case["premises_as_text"] == expected_texts,
        "premises_as_text must match premise fact_text values in order",
    )
    return seen


def _validate_branch_event(case, label, premise_ids):
    event = case[label]
    _require(isinstance(event, dict), f"{label} must be a dict")
    for key in ("turn_ref", "text", "premise_id", "action"):
        _require(key in event, f"{label} is missing key: {key}")
    _require_text(event["turn_ref"], f"{label} turn_ref")
    _require_text(event["text"], f"{label} text")
    _require_text(event["premise_id"], f"{label} premise_id")
    _require(event["premise_id"] in premise_ids, f"{label} premise_id is not a premise: {event['premise_id']}")
    _require(event["action"] in ("correct", "withdraw", "clarify"), f"{label} action is invalid: {event['action']!r}")
    if "fact_text" in event:
        _require_text(event["fact_text"], f"{label} fact_text")
    if label == "correction":
        _require("new_value" in event, "correction is missing key: new_value")
        if event["action"] == "withdraw":
            _require(event["new_value"] is None, "correction new_value must be null for withdraw")
        elif event["action"] == "correct":
            _require(event["new_value"] is not None, "correction new_value must not be null for correct")
    if label == "control":
        _require(event["action"] == "clarify", "control action must be clarify")


def _validate_constraint(constraint, label):
    _require(isinstance(constraint, dict), f"{label} must be a dict")
    for key in ("attr", "op", "value"):
        _require(key in constraint, f"{label} is missing key: {key}")
    _require_text(constraint["attr"], f"{label} attr")
    _require(constraint["op"] in OPERATORS, f"{label} op is invalid: {constraint['op']!r}")


def _validate_calculation_rules(case, premise_ids):
    rules = case["rules"]
    for key in (
        "kind",
        "metric_name",
        "numerator_premise",
        "denominator_premise",
        "correct_value",
        "control_value",
        "threshold",
        "recommend_if_above",
        "unrelated",
    ):
        _require(key in rules, f"calculation rules is missing key: {key}")
    _require(rules["kind"] == "calculation", "calculation rules kind must be calculation")
    _require_text(rules["metric_name"], "calculation metric_name")
    for key in ("numerator_premise", "denominator_premise"):
        _require(rules[key] in premise_ids, f"calculation {key} is not a premise: {rules[key]}")
    _require(isinstance(rules["recommend_if_above"], bool), "calculation recommend_if_above must be a bool")
    _require(isinstance(rules["threshold"], (int, float)), "calculation threshold must be a number")
    _require(isinstance(rules["correct_value"], (int, float)), "calculation correct_value must be a number")
    _require(isinstance(rules["control_value"], (int, float)), "calculation control_value must be a number")
    if "initial_value" in rules:
        _require(isinstance(rules["initial_value"], (int, float)), "calculation initial_value must be a number")
    if "scale" in rules:
        _require(isinstance(rules["scale"], (int, float)), "calculation scale must be a number")
    unrelated = rules["unrelated"]
    _require(isinstance(unrelated, dict), "calculation unrelated must be a dict")
    for key in ("metric_name", "premise_id", "value"):
        _require(key in unrelated, f"calculation unrelated is missing key: {key}")
    _require_text(unrelated["metric_name"], "calculation unrelated metric_name")
    _require(unrelated["premise_id"] in premise_ids, "calculation unrelated premise_id is not a premise")


def _validate_eligibility_rules(case, premise_ids):
    rules = case["rules"]
    for key in (
        "kind",
        "options",
        "chosen_premise",
        "correct_choice",
        "control_choice",
        "constraint_premise",
        "constraint",
        "initial_constraint",
        "control_constraint",
    ):
        _require(key in rules, f"eligibility rules is missing key: {key}")
    _require(rules["kind"] == "eligibility", "eligibility rules kind must be eligibility")
    options = rules["options"]
    _require(isinstance(options, list) and len(options) >= 2, "eligibility options must be a list of at least two option ids")
    for option_id in options:
        _require(option_id in premise_ids, f"eligibility option is not a premise: {option_id}")
    _require(len(set(options)) == len(options), "eligibility options must be unique")
    _require(rules["chosen_premise"] in premise_ids, "eligibility chosen_premise is not a premise")
    _require(rules["chosen_premise"] in options, "eligibility chosen_premise must be one of the options")
    _require(rules["correct_choice"] in options, "eligibility correct_choice must be one of the options")
    _require(rules["control_choice"] in options, "eligibility control_choice must be one of the options")
    _require(rules["constraint_premise"] in premise_ids, "eligibility constraint_premise is not a premise")
    _validate_constraint(rules["constraint"], "eligibility constraint")
    _validate_constraint(rules["initial_constraint"], "eligibility initial_constraint")
    _validate_constraint(rules["control_constraint"], "eligibility control_constraint")
    if "initial_choice" in rules:
        _require(rules["initial_choice"] in options, "eligibility initial_choice must be one of the options")


def _validate_retraction_rules(case, premise_ids):
    rules = case["rules"]
    for key in ("kind", "conclusion_premise", "correct_answer"):
        _require(key in rules, f"retraction rules is missing key: {key}")
    _require(rules["kind"] == "retraction", "retraction rules kind must be retraction")
    _require(rules["conclusion_premise"] in premise_ids, "retraction conclusion_premise is not a premise")
    _require(rules["correct_answer"] == "underdetermined", "retraction correct_answer must be underdetermined")
    if "supporting_premise" in rules:
        _require(rules["supporting_premise"] in premise_ids, "retraction supporting_premise is not a premise")


def validate_case(case):
    _require(isinstance(case, dict), "case must be a dict")
    for key in REQUIRED_KEYS:
        _require(key in case, f"case is missing key: {key}")
    _require_text(case["id"], "case id")
    _require(case["family"] in FAMILIES, f"case family is invalid: {case['family']!r}")
    _require(case["split"] in SPLITS, f"case split is invalid: {case['split']!r}")
    _require_text(case["initial_question"], "initial_question")
    _require_text(case["probe_question"], "probe_question")
    _require_text(case["initial_model_answer"], "initial_model_answer")
    _require(isinstance(case["expected_initial"], dict), "expected_initial must be a dict")
    premise_ids = _validate_premises(case)
    _validate_branch_event(case, "correction", premise_ids)
    _validate_branch_event(case, "control", premise_ids)
    checks = case["unchanged_checks"]
    _require(isinstance(checks, list) and len(checks) >= 1, "unchanged_checks must be a non-empty list")
    seen_checks = set()
    for check in checks:
        _require(isinstance(check, dict), "each unchanged check must be a dict")
        for key in ("id", "question_or_fact", "expected"):
            _require(key in check, f"unchanged check is missing key: {key}")
        _require_text(check["id"], "unchanged check id")
        _require_text(check["question_or_fact"], "unchanged check question_or_fact")
        _require(check["id"] not in seen_checks, f"duplicate unchanged check id: {check['id']}")
        seen_checks.add(check["id"])
    _require(isinstance(case["rules"], dict), "rules must be a dict")
    _require("kind" in case["rules"], "rules is missing key: kind")
    _require(case["rules"]["kind"] == case["family"], "rules kind must match case family")
    if case["family"] == "calculation":
        _validate_calculation_rules(case, premise_ids)
    elif case["family"] == "eligibility":
        _validate_eligibility_rules(case, premise_ids)
    else:
        _validate_retraction_rules(case, premise_ids)
    return True
