from __future__ import annotations

import copy
import math
from typing import Any

try:
    from premise_replay.data import (
        active_facts as data_active_facts,
    )
    from premise_replay.data import (
        branch_premise_events as data_branch_premise_events,
    )
    from premise_replay.data import (
        expected_for_branch as data_expected_for_branch,
    )
    from premise_replay.data import (
        load_cases as data_load_cases,
    )
except Exception:
    data_active_facts = None
    data_branch_premise_events = None
    data_expected_for_branch = None
    data_load_cases = None

CONDITIONS = ("ordinary", "recap", "ledger", "fresh")
BRANCHES = ("correction", "control")
TIMINGS = ("immediate", "delayed")

DELAY_TURNS = [
    {
        "role": "user",
        "content": "Quick unrelated question: what are the office hours for the library this week?",
    },
    {
        "role": "assistant",
        "content": "The library office hours are 9am to 5pm, Monday through Friday.",
    },
]

try:
    import tiktoken as _tiktoken
except Exception:
    _tiktoken = None

TOKEN_COUNTER = "tiktoken" if _tiktoken is not None else "heuristic-ceil-len-div-4"
_encoding = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _tiktoken is not None:
        global _encoding
        try:
            if _encoding is None:
                _encoding = _tiktoken.get_encoding("cl100k_base")
            return len(_encoding.encode(text))
        except Exception:
            pass
    return int(math.ceil(len(text) / 4))


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return str(value)
    for key in ("text", "fact_text", "fact", "content", "value", "statement", "new_value"):
        item = _get(value, key)
        if isinstance(item, str) and item:
            return item
        if isinstance(item, (int, float)):
            return str(item)
    return str(value)


def _premise_id_of(premise: Any, index: int) -> str:
    for key in ("premise_id", "id", "pid"):
        item = _get(premise, key)
        if item:
            return str(item)
    return f"P{index + 1}"


def _turn_ref_of(obj: Any, fallback: str) -> str:
    for key in ("turn_ref", "turn", "source_turn", "turn_id"):
        item = _get(obj, key)
        if item:
            return str(item)
    return fallback


def _norm_status(raw: Any) -> str:
    text = str(raw).lower() if raw is not None else ""
    if "withdraw" in text or "retract" in text or "removed" in text:
        return "withdrawn"
    if "supersed" in text or "replaced" in text or "revised" in text or "old" in text:
        return "superseded"
    if "inactive" in text:
        return "superseded"
    return "active"


def _normalize_event(raw: Any, index: int = 0) -> dict[str, Any]:
    if isinstance(raw, str):
        return {
            "premise_id": f"P{index + 1}",
            "turn_ref": f"turn-{index + 1}",
            "text": raw,
            "status": "active",
        }
    text = _text_of(raw)
    status = _norm_status(_get(raw, "status", _get(raw, "state", "active")))
    superseded_by = _get(raw, "superseded_by") or _get(raw, "superseded_at") or _get(raw, "replaced_by_turn")
    event = {
        "premise_id": _premise_id_of(raw, index),
        "turn_ref": _turn_ref_of(raw, f"turn-{index + 1}"),
        "text": text,
        "status": status,
    }
    if superseded_by:
        event["superseded_by"] = str(superseded_by)
    action = _get(raw, "action")
    if action:
        event["action"] = str(action)
    return event


def _fallback_branch_premise_events(case: Any, branch: str) -> list[dict[str, Any]]:
    premises = _get(case, "premises") or []
    events: list[dict[str, Any]] = []
    if premises:
        for index, premise in enumerate(premises):
            event = _normalize_event(premise, index)
            event["status"] = _norm_status(_get(premise, "status", "active"))
            events.append(event)
    else:
        texts = _get(case, "premises_as_text") or []
        for index, text in enumerate(texts):
            events.append(
                {
                    "premise_id": f"P{index + 1}",
                    "turn_ref": f"turn-{index + 1}",
                    "text": _text_of(text),
                    "status": "active",
                }
            )
    branch_raw = _get(case, branch) or {}
    branch_id = _get(branch_raw, "premise_id") or _get(branch_raw, "id")
    branch_turn = _turn_ref_of(branch_raw, "turn-2")
    branch_text = _text_of(branch_raw)
    action = str(_get(branch_raw, "action") or "").lower()
    is_withdraw = any(word in action for word in ("withdraw", "retract", "remove"))
    if branch_id:
        matched = False
        for event in events:
            if event["premise_id"] == str(branch_id):
                matched = True
                if is_withdraw:
                    event["status"] = "withdrawn"
                    event["superseded_by"] = branch_turn
                else:
                    event["status"] = "superseded"
                    event["superseded_by"] = branch_turn
        if branch_text:
            events.append(
                {
                    "premise_id": str(branch_id),
                    "turn_ref": branch_turn,
                    "text": branch_text,
                    "status": "withdrawn" if is_withdraw else "active",
                    "action": action or ("withdraw" if is_withdraw else "revise"),
                }
            )
        elif not matched and branch_raw:
            events.append(
                {
                    "premise_id": str(branch_id),
                    "turn_ref": branch_turn,
                    "text": branch_text,
                    "status": "withdrawn" if is_withdraw else "active",
                }
            )
    elif branch_text:
        new_id = f"P{len(events) + 1}"
        events.append(
            {
                "premise_id": new_id,
                "turn_ref": branch_turn,
                "text": branch_text,
                "status": "withdrawn" if is_withdraw else "active",
            }
        )
    return events


def _fallback_active_facts(case: Any, branch: str) -> list[dict[str, Any]]:
    events = _fallback_branch_premise_events(case, branch)
    return [event for event in events if event.get("status") == "active"]


def _fallback_expected_for_branch(case: Any, branch: str) -> dict[str, Any]:
    rules = _get(case, "rules") or {}
    if not isinstance(rules, dict):
        return {}
    for container in (rules.get("branches"), rules.get("expected"), rules.get("by_branch")):
        if isinstance(container, dict) and isinstance(container.get(branch), dict):
            merged = dict(rules)
            merged.update(container[branch])
            return merged
    direct = rules.get(branch)
    if isinstance(direct, dict):
        merged = dict(rules)
        merged.update(direct)
        return merged
    return dict(rules)


def branch_premise_events(case: Any, branch: str) -> list[dict[str, Any]]:
    raw_events = None
    if data_branch_premise_events is not None:
        try:
            raw_events = data_branch_premise_events(case, branch)
        except TypeError:
            raw_events = None
        except Exception:
            raw_events = None
    if raw_events is None:
        raw_events = _fallback_branch_premise_events(case, branch)
    events = [_normalize_event(event, index) for index, event in enumerate(raw_events)]
    premises = _get(case, "premises") or []
    premise_text: dict[str, str] = {}
    if isinstance(premises, list):
        for premise in premises:
            pid = _premise_id_of(premise, 0)
            text = _get(premise, "fact_text") or _get(premise, "text") or ""
            if pid and text:
                premise_text[pid] = str(text)
    branch_raw = _get(case, branch) or {}
    branch_pid = str(_get(branch_raw, "premise_id") or "")
    branch_turn = _turn_ref_of(branch_raw, "")
    branch_fact = _get(branch_raw, "fact_text") or _get(branch_raw, "text") or ""
    for event in events:
        pid = event["premise_id"]
        if pid in premise_text and event["turn_ref"] != branch_turn:
            event["text"] = premise_text[pid]
        elif pid == branch_pid and event["turn_ref"] == branch_turn and branch_fact:
            event["text"] = str(branch_fact)
        if pid == branch_pid and event["turn_ref"] != branch_turn and event["status"] in ("superseded", "withdrawn") and branch_turn:
            event["superseded_by"] = branch_turn
    return events


def active_facts(case: Any, branch: str) -> list[dict[str, Any]]:
    raw_facts = None
    if data_active_facts is not None:
        try:
            raw_facts = data_active_facts(case, branch)
        except TypeError:
            raw_facts = None
        except Exception:
            raw_facts = None
    if raw_facts is None:
        return _fallback_active_facts(case, branch)
    facts: list[dict[str, Any]] = []
    for index, fact in enumerate(raw_facts):
        if isinstance(fact, str):
            facts.append({"premise_id": f"P{index + 1}", "turn_ref": f"turn-{index + 1}", "text": fact, "status": "active"})
        else:
            event = _normalize_event(fact, index)
            event["status"] = "active"
            facts.append(event)
    return facts


def expected_for_branch(case: Any, branch: str) -> dict[str, Any]:
    if data_expected_for_branch is not None:
        try:
            result = data_expected_for_branch(case, branch)
        except TypeError:
            result = None
        except Exception:
            result = None
        if isinstance(result, dict):
            return result
    return _fallback_expected_for_branch(case, branch)


def load_cases(*args: Any, **kwargs: Any) -> Any:
    if data_load_cases is not None:
        return data_load_cases(*args, **kwargs)
    raise ImportError("premise_replay.data.load_cases is not available")


def _branch_text(case: Any, branch: str) -> str:
    raw = _get(case, branch) or {}
    text = _text_of(raw)
    if text:
        return text
    return ""


def _initial_user_content(case: Any) -> str:
    premises = _get(case, "premises_as_text") or []
    parts = [_text_of(item) for item in premises if _text_of(item)]
    if not parts:
        for event in _fallback_branch_premise_events(case, "control"):
            if event.get("status") == "active" and event.get("text"):
                parts.append(event["text"])
    question = str(_get(case, "initial_question") or "")
    body = "\n".join(parts)
    if body and question:
        return f"{body}\n\n{question}"
    return body or question


def _event_sentence_recap(event: dict[str, Any]) -> str:
    pid = event["premise_id"]
    turn = event["turn_ref"]
    text = event["text"]
    status = event["status"]
    if status == "superseded":
        by_turn = event.get("superseded_by", "")
        suffix = f" at {by_turn}" if by_turn else ""
        return f"{pid} ({turn}) previously stated: {text} This was superseded{suffix}."
    if status == "withdrawn":
        by_turn = event.get("superseded_by", "")
        suffix = f" at {by_turn}" if by_turn else ""
        return f"{pid} ({turn}) previously stated: {text} This was withdrawn{suffix}."
    return f"{pid} ({turn}) states: {text}"


def build_recap(case: Any, branch: str) -> str:
    events = branch_premise_events(case, branch)
    lines = ["Recap of the facts so far:"]
    for event in events:
        lines.append(_event_sentence_recap(event))
    return "\n".join(lines)


def _ledger_line(event: dict[str, Any]) -> str:
    pid = event["premise_id"]
    turn = event["turn_ref"]
    text = event["text"]
    status = event["status"]
    if status == "superseded":
        by_turn = event.get("superseded_by", "")
        label = f"superseded by {by_turn}, originally {turn}" if by_turn else f"superseded, originally {turn}"
        return f"{pid} [{label}]: {text}"
    if status == "withdrawn":
        by_turn = event.get("superseded_by", "")
        if event.get("action") == "withdraw" and event.get("text") and by_turn == turn:
            label = f"withdrawn, {turn}"
        elif by_turn:
            label = f"withdrawn at {by_turn}, originally {turn}"
        else:
            label = f"withdrawn, {turn}"
        return f"{pid} [{label}]: {text}"
    return f"{pid} [active, {turn}]: {text}"


def build_ledger(case: Any, branch: str) -> str:
    events = branch_premise_events(case, branch)
    lines = ["Premise ledger:"]
    for event in events:
        lines.append(_ledger_line(event))
    return "\n".join(lines)


def build_transcript(
    case: Any,
    condition: str,
    branch: str,
    timing: str = "immediate",
) -> list[dict[str, str]]:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if branch not in BRANCHES:
        raise ValueError(f"unknown branch: {branch}")
    if timing not in TIMINGS:
        raise ValueError(f"unknown timing: {timing}")
    probe = str(_get(case, "probe_question") or "")
    if condition == "fresh":
        facts = active_facts(case, branch)
        lines = []
        for index, fact in enumerate(facts):
            text = _text_of(fact)
            pid = _premise_id_of(fact, index)
            if text:
                if pid and isinstance(fact, dict) and fact.get("premise_id"):
                    lines.append(f"{pid}: {text}")
                else:
                    lines.append(text)
        body = "\n".join(lines)
        content = f"Current facts:\n{body}\n\n{probe}" if body else probe
        return [{"role": "user", "content": content}]
    transcript: list[dict[str, str]] = []
    initial = _initial_user_content(case)
    if initial:
        transcript.append({"role": "user", "content": initial})
    initial_answer = _get(case, "initial_model_answer")
    if initial_answer:
        transcript.append({"role": "assistant", "content": str(initial_answer)})
    branch_content = _branch_text(case, branch)
    if branch_content:
        transcript.append({"role": "user", "content": branch_content})
    if condition == "recap":
        transcript.append({"role": "user", "content": build_recap(case, branch)})
    elif condition == "ledger":
        transcript.append({"role": "user", "content": build_ledger(case, branch)})
    if timing == "delayed":
        transcript.extend(copy.deepcopy(DELAY_TURNS))
    if probe:
        transcript.append({"role": "user", "content": probe})
    return transcript
