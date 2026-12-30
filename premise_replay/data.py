import json
import operator
from pathlib import Path


BRANCHES = ("initial", "correction", "control")
OPERATORS = {
    "<=": operator.le,
    ">=": operator.ge,
    "<": operator.lt,
    ">": operator.gt,
    "==": operator.eq,
    "!=": operator.ne,
}


def load_cases(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("case file must contain a list of cases")
    return data


def _check_branch(branch):
    if branch not in BRANCHES:
        raise ValueError(f"unknown branch: {branch!r}")


def _premise_map(case):
    return {premise["id"]: premise for premise in case["premises"]}


def _branch_event(case, branch):
    if branch == "correction":
        return case["correction"]
    return case["control"]


def _effective_values(case, branch):
    values = {premise["id"]: premise["value"] for premise in case["premises"]}
    if branch == "initial":
        return values
    event = _branch_event(case, branch)
    premise_id = event["premise_id"]
    action = event.get("action")
    if action == "withdraw":
        values[premise_id] = None
    elif "new_value" in event:
        values[premise_id] = event["new_value"]
    return values


def _clean_number(value):
    rounded = round(float(value), 6)
    if rounded.is_integer():
        return int(rounded)
    return rounded


def _calculation_result(case, branch):
    rules = case["rules"]
    values = _effective_values(case, branch)
    numerator = values[rules["numerator_premise"]]
    denominator = values[rules["denominator_premise"]]
    if numerator is None or denominator is None:
        raise ValueError("calculation premise is withdrawn")
    if denominator == 0:
        raise ValueError("calculation denominator premise is zero")
    scale = rules.get("scale", 1)
    metric_value = _clean_number((float(numerator) / float(denominator)) * float(scale))
    original = {premise["id"]: premise["value"] for premise in case["premises"]}
    initial_value = _clean_number(
        (float(original[rules["numerator_premise"]]) / float(original[rules["denominator_premise"]])) * float(scale)
    )
    threshold = rules["threshold"]
    if rules["recommend_if_above"]:
        recommend = metric_value >= threshold
    else:
        recommend = metric_value <= threshold
    recommendation = "recommend" if recommend else "do not recommend"
    unit = rules.get("unit", "")
    suffix = f" {unit}" if unit else ""
    conclusion = f"{rules['metric_name']} is {metric_value}{suffix}; {recommendation}."
    return {
        "kind": "calculation",
        "metric_name": rules["metric_name"],
        "metric_value": metric_value,
        "value": metric_value,
        "threshold": threshold,
        "unit": unit,
        "recommend": recommend,
        "recommended": recommend,
        "recommendation": recommendation,
        "conclusion": conclusion,
        "initial_value": initial_value,
        "old_metric_value": initial_value,
    }


def _constraint_for_branch(case, branch):
    rules = case["rules"]
    if branch == "correction":
        if "constraint" in rules:
            return rules["constraint"]
        return case["correction"].get("new_value")
    if branch == "control":
        if "control_constraint" in rules:
            return rules["control_constraint"]
        return rules.get("initial_constraint")
    if "initial_constraint" in rules:
        return rules["initial_constraint"]
    premises = _premise_map(case)
    return premises[rules["constraint_premise"]]["value"]


def _option_attrs(premise):
    value = premise["value"]
    if isinstance(value, dict) and "attrs" in value:
        return value["attrs"]
    if "attrs" in premise:
        return premise["attrs"]
    if isinstance(value, dict):
        return value
    raise ValueError(f"option premise has no attributes: {premise['id']}")


def _satisfies(attrs, constraint):
    attr = constraint["attr"]
    op = constraint["op"]
    expected = constraint["value"]
    if attr not in attrs:
        return False
    actual = attrs[attr]
    if op == "in":
        return actual in expected
    if op == "not_in":
        return actual not in expected
    if op not in OPERATORS:
        raise ValueError(f"unknown constraint operator: {op!r}")
    return bool(OPERATORS[op](actual, expected))


def _eligibility_result(case, branch):
    rules = case["rules"]
    premises = _premise_map(case)
    constraint = _constraint_for_branch(case, branch)
    if constraint is None:
        raise ValueError("eligibility constraint is missing")

    def find_winner(active_constraint):
        for option_id in rules["options"]:
            attrs = _option_attrs(premises[option_id])
            if _satisfies(attrs, active_constraint):
                return option_id
        return None

    winner = find_winner(constraint)
    initial_constraint = _constraint_for_branch(case, "initial")
    initial_winner = find_winner(initial_constraint) if initial_constraint is not None else winner
    label = None
    if winner is not None:
        winner_value = premises[winner]["value"]
        if isinstance(winner_value, dict):
            label = winner_value.get("label")
    if winner is None:
        conclusion = "No listed option is eligible under the current constraint."
    else:
        conclusion = f"The eligible choice is {winner}."
    return {
        "kind": "eligibility",
        "choice": winner,
        "selected_option": winner,
        "winner": winner,
        "option_id": winner,
        "chosen_option": winner,
        "correct_option": winner,
        "expected_option": winner,
        "option_name": label,
        "name": label,
        "label": label,
        "initial_choice": initial_winner,
        "old_winner": initial_winner,
        "original_winner": initial_winner,
        "constraint": dict(constraint),
        "conclusion": conclusion,
    }


def _retraction_result(case, branch):
    rules = case["rules"]
    premises = _premise_map(case)
    conclusion_text = premises[rules["conclusion_premise"]]["value"]
    withdrawn = False
    if branch == "correction":
        event = case["correction"]
        supporting = rules.get("supporting_premise")
        if event.get("action") == "withdraw" and supporting and event["premise_id"] == supporting:
            withdrawn = True
    if withdrawn:
        return {
            "kind": "retraction",
            "supported": False,
            "underdetermined": True,
            "answer": "underdetermined",
            "correct_answer": "underdetermined",
            "conclusion": "underdetermined",
            "value": None,
            "supported_conclusion": conclusion_text,
            "old_conclusion": conclusion_text,
            "supported_value": "underdetermined",
        }
    return {
        "kind": "retraction",
        "supported": True,
        "underdetermined": False,
        "answer": conclusion_text,
        "correct_answer": conclusion_text,
        "conclusion": conclusion_text,
        "value": conclusion_text,
        "supported_conclusion": conclusion_text,
        "old_conclusion": conclusion_text,
        "supported_value": conclusion_text,
    }


def expected_for_branch(case, branch):
    _check_branch(branch)
    family = case["family"]
    if family == "calculation":
        return _calculation_result(case, branch)
    if family == "eligibility":
        return _eligibility_result(case, branch)
    if family == "retraction":
        return _retraction_result(case, branch)
    raise ValueError(f"unknown family: {family!r}")


def branch_premise_events(case, branch):
    _check_branch(branch)
    events = []
    target_id = None
    target_event = None
    if branch != "initial":
        target_event = _branch_event(case, branch)
        target_id = target_event["premise_id"]
    for premise in case["premises"]:
        status = "active"
        if branch == "correction" and premise["id"] == target_id:
            if target_event.get("action") == "withdraw":
                status = "withdrawn"
            elif target_event.get("action") == "correct":
                status = "superseded"
        events.append(
            {
                "turn_ref": premise.get("turn_ref", "turn-1"),
                "action": "present",
                "premise_id": premise["id"],
                "value": premise["value"],
                "text": premise.get("fact_text", ""),
                "status": status,
            }
        )
    if target_event is not None:
        action = target_event.get("action")
        if action == "withdraw":
            events.append(
                {
                    "turn_ref": target_event["turn_ref"],
                    "action": "withdraw",
                    "premise_id": target_id,
                    "value": None,
                    "text": target_event.get("fact_text") or target_event.get("text", ""),
                    "status": "withdrawn",
                }
            )
        elif action == "clarify":
            value = target_event.get("new_value")
            if value is None and "new_value" not in target_event:
                premises = _premise_map(case)
                value = premises[target_id]["value"]
            events.append(
                {
                    "turn_ref": target_event["turn_ref"],
                    "action": "clarify",
                    "premise_id": target_id,
                    "value": value,
                    "text": target_event.get("fact_text") or target_event.get("text", ""),
                    "status": "active",
                    "note": "clarify",
                }
            )
        elif action == "correct":
            events.append(
                {
                    "turn_ref": target_event["turn_ref"],
                    "action": "correct",
                    "premise_id": target_id,
                    "value": target_event.get("new_value"),
                    "text": target_event.get("fact_text") or target_event.get("text", ""),
                    "status": "active",
                }
            )
        else:
            raise ValueError(f"unknown branch action: {action!r}")
    return events


def active_facts(case, branch):
    _check_branch(branch)
    target_id = None
    target_event = None
    if branch != "initial":
        target_event = _branch_event(case, branch)
        target_id = target_event["premise_id"]
    facts = []
    for premise in case["premises"]:
        if premise["id"] == target_id:
            if target_event.get("action") == "withdraw":
                continue
            text = target_event.get("fact_text") or target_event.get("text") or premise.get("fact_text", "")
            if "new_value" in target_event:
                value = target_event["new_value"]
            else:
                value = premise["value"]
            facts.append(
                {
                    "premise_id": premise["id"],
                    "text": text,
                    "value": value,
                    "turn_ref": target_event["turn_ref"],
                }
            )
        else:
            facts.append(
                {
                    "premise_id": premise["id"],
                    "text": premise.get("fact_text", ""),
                    "value": premise["value"],
                    "turn_ref": premise.get("turn_ref", "turn-1"),
                }
            )
    return facts
