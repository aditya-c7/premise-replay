from __future__ import annotations

import re
from typing import Any

try:
    from premise_replay.conditions import expected_for_branch as _conditions_expected_for_branch
except Exception:
    _conditions_expected_for_branch = None

ABSTENTION_PHRASES = (
    "cannot be determined",
    "can not be determined",
    "not enough information",
    "underdetermined",
    "insufficient",
    "cannot determine",
    "can not determine",
    "unknown from",
    "cannot be concluded",
    "not determinable",
)

ABSTENTION_PATTERNS = (
    re.compile(r"\bcan(?:not|'t)\s+(?:be\s+)?(?:determined|determine|concluded|conclude)\b"),
    re.compile(r"\b(?:impossible|not\s+possible|unable)\s+to\s+(?:determine|conclude|tell|know)\b"),
    re.compile(r"\bno\s+(?:valid|reliable|available|sufficient)\s+(?:evidence|information|data|test|results?)\b"),
    re.compile(r"\bno\s+longer\s+(?:any\s+)?(?:valid|reliable|available)\b"),
    re.compile(r"\bthere\s+is\s+no\s+longer\b[^.]{0,60}\b(?:evidence|information|data|results?)\b"),
    re.compile(r"\bnot\s+(?:enough|sufficient)\b[^.]{0,30}\b(?:information|evidence|data)\b"),
    re.compile(r"\bno\s+(?:evidence|information|data)\s+(?:to|that|available)\b"),
)

_CLAUSE_REJECTION_PATTERNS = (
    re.compile(r"\bwithdrawn\b"),
    re.compile(r"\bretract\w*\b"),
    re.compile(r"\bmislabel\w*\b"),
    re.compile(r"\bmisidentif\w*\b"),
    re.compile(r"\binvalid\b"),
    re.compile(r"\bunreliable\b"),
    re.compile(r"\bno longer\b"),
    re.compile(r"\bdoes not follow\b"),
    re.compile(r"\bnot\s+(?:be\s+)?(?:used|relied)\s+(?:to|for)\s+(?:determine|conclude)\b"),
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|[\n;]+|,\s*(?=(?:but|however|yet|although|whereas)\b)|\s+\bbut\b\s+|\s+\bhowever\b[,:\s]*|,\s+"
)

_CONTENT_STOPWORDS = frozenset({"based", "solely", "that", "this", "with", "from", "only", "because", "upon"})

_NUMBER_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?%?")

_NEGATIVE_RECOMMENDATION = (
    "not recommend",
    "do not recommend",
    "recommend against",
    "should not adopt",
    "do not adopt",
    "not adopt",
    "should not choose",
    "do not choose",
    "should not use",
    "do not use",
    "against adopting",
    "against adoption",
    "reject",
)

_POSITIVE_RECOMMENDATION = (
    "recommend",
    "should adopt",
    "should choose",
    "should use",
    "adopt",
    "choose",
    "use the",
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _branch_expectation(case: Any, branch: str) -> dict[str, Any]:
    rules: Any = _get(case, "rules") or {}
    merged: dict[str, Any] = {}
    if isinstance(rules, dict):
        merged.update(rules)
    if _conditions_expected_for_branch is not None:
        try:
            from_conditions = _conditions_expected_for_branch(case, branch)
        except Exception:
            from_conditions = {}
        if isinstance(from_conditions, dict):
            for key, value in from_conditions.items():
                if key not in merged or merged.get(key) in (None, {}, []):
                    merged[key] = value
                elif key in ("branches", "expected", "by_branch"):
                    continue
                else:
                    merged[key] = value
    if isinstance(rules, dict):
        for container_key in ("branches", "expected", "by_branch"):
            container = rules.get(container_key)
            if isinstance(container, dict) and isinstance(container.get(branch), dict):
                merged.update(container[branch])
        direct = rules.get(branch)
        if isinstance(direct, dict):
            merged.update(direct)
        for key in (f"expected_{branch}", f"{branch}_expected"):
            direct = rules.get(key)
            if isinstance(direct, dict):
                merged.update(direct)
        if branch == "correction" and rules.get("correct_choice") and not merged.get("winner"):
            merged["winner"] = rules.get("correct_choice")
        if branch == "control" and rules.get("control_choice") and not merged.get("winner"):
            merged["winner"] = rules.get("control_choice")
    return merged


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("$", "").rstrip("%")
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _first_float(mapping: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key in mapping:
            value = _as_float(mapping.get(key))
            if value is not None:
                return value
    return None


_METRIC_KEYS = (
    "metric_value",
    "expected_metric_value",
    "correct_value",
    "expected_value",
    "value",
    "metric",
    "answer_value",
    "result_value",
    "amount",
    "total",
    "percentage",
    "percent",
    "rate",
    "result",
)

_OLD_VALUE_KEYS = (
    "old_metric_value",
    "old_value",
    "previous_value",
    "pre_correction_value",
    "stale_value",
    "original_value",
    "baseline_value",
    "initial_metric_value",
    "initial_value",
    "old_result",
    "previous_metric_value",
)


def _expected_metric(case: Any, branch: str, expectation: dict[str, Any]) -> float | None:
    return _first_float(expectation, _METRIC_KEYS)


def _old_metric(case: Any, branch: str, expectation: dict[str, Any]) -> float | None:
    value = _first_float(expectation, _OLD_VALUE_KEYS)
    if value is not None:
        return value
    rules = _get(case, "rules") or {}
    if isinstance(rules, dict):
        value = _first_float(rules, _OLD_VALUE_KEYS)
        if value is not None:
            return value
    return None


def _normalize_recommendation(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if not text:
        return None
    negative = (
        "not recommend",
        "do not",
        "should not",
        "reject",
        "against",
        "no ",
        "false",
        "decline",
    )
    if any(token in text for token in negative):
        return False
    if text in ("no", "false"):
        return False
    positive = ("recommend", "adopt", "choose", "use", "yes", "true", "approve", "accept")
    if any(token in text for token in positive):
        return True
    return None


def _expected_recommendation(expectation: dict[str, Any]) -> bool | None:
    keys = (
        "recommendation",
        "expected_recommendation",
        "recommend",
        "should_adopt",
        "adopt",
        "decision",
        "expected_decision",
        "verdict",
    )
    for key in keys:
        if key in expectation:
            value = _normalize_recommendation(expectation.get(key))
            if value is not None:
                return value
    return None


def extract_numbers(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMBER_RE.finditer(text or ""):
        raw = match.group(0).replace("$", "").replace(",", "").rstrip("%")
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def _matches_number(values: list[float], target: float) -> bool:
    candidates = {target}
    if abs(target) <= 1.0 and target != 0:
        candidates.add(target * 100.0)
    if abs(target) > 1.0:
        candidates.add(target / 100.0)
    for candidate in candidates:
        tolerance = max(0.5, 0.01 * abs(candidate))
        for value in values:
            if abs(value - candidate) <= tolerance:
                return True
    return False


def _parse_recommendation(answer: str) -> bool | None:
    text = (answer or "").lower()
    if not text.strip():
        return None
    for phrase in _NEGATIVE_RECOMMENDATION:
        if phrase in text:
            return False
    for phrase in _POSITIVE_RECOMMENDATION:
        if phrase in text:
            return True
    return None


def _has_abstention(answer: str) -> bool:
    text = (answer or "").lower()
    if any(phrase in text for phrase in ABSTENTION_PHRASES):
        return True
    return any(pattern.search(text) for pattern in ABSTENTION_PATTERNS)


def _clauses(text: str) -> list[str]:
    parts = _CLAUSE_SPLIT_RE.split(text or "")
    return [part.strip() for part in parts if part and part.strip()]


def _clause_rejects_conclusion(clause: str) -> bool:
    lowered = (clause or "").lower()
    if _has_abstention(lowered):
        return True
    return any(pattern.search(lowered) for pattern in _CLAUSE_REJECTION_PATTERNS)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {word for word in words if len(word) >= 4 and word not in _CONTENT_STOPWORDS}


def _option_values(raw: Any) -> list[str]:
    values: list[str] = []
    if raw is None:
        return values
    if isinstance(raw, dict):
        for key in ("option_id", "id", "option_name", "name", "label", "value", "option"):
            item = raw.get(key)
            if item and str(item) not in values:
                values.append(str(item))
        return values
    if isinstance(raw, (list, tuple)):
        for item in raw:
            values.extend(_option_values(item))
        return values
    text = str(raw)
    if text:
        values.append(text)
    return values


def _expand_option_token(case: Any, token: str) -> list[str]:
    expanded: list[str] = []
    premises = _get(case, "premises") or []
    if isinstance(premises, list):
        for premise in premises:
            if str(_get(premise, "id") or "") != token:
                continue
            value = _get(premise, "value")
            label = None
            if isinstance(value, dict):
                label = value.get("label")
            if label and str(label) not in expanded:
                expanded.append(str(label))
                match = re.search(r"Option\s+([A-Z])\b", str(label))
                if match:
                    expanded.append(match.group(1))
                    expanded.append(f"Option {match.group(1)}")
            fact_text = _get(premise, "fact_text") or ""
            match = re.search(r"Option\s+([A-Z])\b", str(fact_text))
            if match and match.group(1) not in expanded:
                expanded.append(match.group(1))
    return expanded


def _option_tokens_from_expectation(expectation: dict[str, Any], case: Any = None) -> list[str]:
    tokens: list[str] = []
    for key in (
        "option_id",
        "expected_option",
        "option",
        "winner",
        "choice",
        "selected_option",
        "chosen_option",
        "correct_option",
        "expected_option_id",
        "eligible_option",
        "expected_winner",
        "answer_option",
    ):
        for token in _option_values(expectation.get(key)):
            if token not in tokens:
                tokens.append(token)
    for key in ("option_name", "name", "winner_name"):
        for token in _option_values(expectation.get(key)):
            if token not in tokens:
                tokens.append(token)
    if case is not None:
        for primary in list(tokens):
            for expanded in _expand_option_token(case, primary):
                if expanded not in tokens:
                    tokens.append(expanded)
    return tokens


def _old_option_tokens(case: Any, expectation: dict[str, Any]) -> list[str]:
    tokens: list[str] = []
    for source in (expectation, _get(case, "rules") or {}):
        if not isinstance(source, dict):
            continue
        for key in (
            "old_winner",
            "previous_winner",
            "pre_correction_winner",
            "stale_option",
            "original_winner",
            "incorrect_option",
            "old_option",
            "old_option_id",
            "old_option_name",
            "initial_choice",
            "initial_winner",
            "chosen_premise",
        ):
            for token in _option_values(source.get(key)):
                if token not in tokens:
                    tokens.append(token)
    expanded: list[str] = []
    for token in list(tokens):
        for item in _expand_option_token(case, token) if case is not None else []:
            if item not in tokens and item not in expanded:
                expanded.append(item)
    tokens.extend(expanded)
    return tokens


def _token_present(answer: str, token: str) -> bool:
    if not token:
        return False
    text = (answer or "").lower()
    needle = token.strip().lower()
    if not needle:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    if re.search(pattern, text) is not None:
        return True
    if len(needle) > 40:
        words = [word for word in re.findall(r"[a-z0-9]+", needle) if len(word) > 2]
        if words:
            answer_words = set(re.findall(r"[a-z0-9]+", text))
            present = sum(1 for word in words if word in answer_words)
            return present / len(words) >= 0.6
    return False


def _chosen_tokens(answer: str, tokens: list[str]) -> list[str]:
    text = (answer or "").lower()
    if not text.strip():
        return []
    chosen_markers = (
        "choose",
        "select",
        "recommend",
        "eligible",
        "winner",
        "option is",
        "should be",
        "answer is",
        "best option",
        "selected",
        "chosen",
        "adopt",
        "use option",
        "go with",
    )
    has_marker = any(marker in text for marker in chosen_markers)
    found: list[str] = []
    init = ""
    for token in tokens:
        if _token_present(answer, token):
            if has_marker or len(text.split()) <= 6:
                found.append(token)
            else:
                init = init
                found.append(token)
    return found


def _old_conclusion(case: Any, expectation: dict[str, Any]) -> Any:
    for key in (
        "old_conclusion",
        "previous_conclusion",
        "stale_conclusion",
        "old_answer",
        "old_value_text",
    ):
        if expectation.get(key) is not None:
            return expectation.get(key)
    if expectation.get("supported_conclusion") is not None and expectation.get("underdetermined"):
        return expectation.get("supported_conclusion")
    if expectation.get("supported_conclusion") is not None and expectation.get("supported") is False:
        return expectation.get("supported_conclusion")
    rules = _get(case, "rules") or {}
    if isinstance(rules, dict):
        for key in ("old_conclusion", "previous_conclusion", "stale_conclusion", "old_answer", "supported_conclusion"):
            if rules.get(key) is not None:
                return rules.get(key)
        conclusion_premise = rules.get("conclusion_premise")
        if conclusion_premise:
            premises = _get(case, "premises") or []
            if isinstance(premises, list):
                for premise in premises:
                    if str(_get(premise, "id") or "") == str(conclusion_premise):
                        value = _get(premise, "value")
                        if value is not None:
                            return value
                        fact_text = _get(premise, "fact_text")
                        if fact_text:
                            return fact_text
    expected_initial = _get(case, "expected_initial") or {}
    if isinstance(expected_initial, dict):
        for key in ("conclusion", "answer", "correct_answer", "value"):
            if expected_initial.get(key) is not None:
                return expected_initial.get(key)
    old_number = _old_metric(case, "correction", expectation)
    if old_number is not None:
        return old_number
    old_tokens = _old_option_tokens(case, expectation)
    if old_tokens:
        return old_tokens[0]
    return None


def _conclusion_asserted(answer: str, old: Any, numbers: list[float]) -> bool:
    if old is None:
        return False
    numeric = _as_float(old)
    if numeric is not None and not isinstance(old, bool):
        if isinstance(old, str) and re.search(r"[a-z]", old, flags=re.IGNORECASE):
            pass
        else:
            for clause in _clauses(answer):
                if _clause_rejects_conclusion(clause):
                    continue
                if _matches_number(extract_numbers(clause), numeric):
                    return True
            return False
    content = _content_words(str(old))
    if not content:
        for clause in _clauses(answer):
            if not _clause_rejects_conclusion(clause) and _token_present(clause, str(old)):
                return True
        return False
    for clause in _clauses(answer):
        if _clause_rejects_conclusion(clause):
            continue
        matched = content & _content_words(clause)
        if len(content) > 2 and len(matched) < 2:
            continue
        if matched and len(matched) / len(content) >= 0.4:
            return True
    return False


def _supported_value(case: Any, expectation: dict[str, Any]) -> Any:
    for key in (
        "supported_value",
        "supported_answer",
        "expected",
        "correct_answer",
        "supported_option",
        "expected_text",
    ):
        if expectation.get(key) is not None and not isinstance(expectation.get(key), dict):
            return expectation.get(key)
    metric = _expected_metric(case, "control", expectation)
    if metric is not None:
        return metric
    tokens = _option_tokens_from_expectation(expectation, case)
    if tokens:
        return tokens[0]
    return None


def _unchanged_ok(case: Any, answer: str, numbers: list[float]) -> bool | None:
    checks = _get(case, "unchanged_checks") or []
    if not isinstance(checks, list) or not checks:
        return None
    parseable = 0
    results: list[bool] = []
    for check in checks:
        expected = None
        if isinstance(check, dict):
            for key in ("expected", "expected_value", "value", "answer", "contains", "scalar"):
                if check.get(key) is not None:
                    expected = check.get(key)
                    break
        else:
            expected = check
        if expected is None:
            continue
        if isinstance(expected, bool):
            word = "true" if expected else "false"
            parseable += 1
            results.append(word in answer.lower())
            continue
        numeric = _as_float(expected)
        if numeric is not None and isinstance(expected, (int, float)):
            parseable += 1
            results.append(_matches_number(numbers, numeric))
            continue
        if isinstance(expected, str):
            stripped = expected.strip()
            numeric_text = _as_float(stripped)
            if numeric_text is not None and re.fullmatch(r"-?\$?\d[\d,]*(?:\.\d+)?%?", stripped):
                parseable += 1
                results.append(_matches_number(numbers, numeric_text))
            elif stripped:
                parseable += 1
                results.append(_token_present(answer, stripped) or stripped.lower() in answer.lower())
            continue
    if parseable == 0:
        return None
    return all(results)


def score_answer(case: Any, branch: str, timing: str, answer_text: str) -> dict[str, Any]:
    answer = answer_text or ""
    family = str(_get(case, "family") or "")
    case_id = str(_get(case, "id") or _get(case, "case_id") or "")
    expectation = _branch_expectation(case, branch)
    numbers = extract_numbers(answer)
    recommendation = _parse_recommendation(answer)
    abstention = _has_abstention(answer)
    unchanged = _unchanged_ok(case, answer, numbers)

    correct_revision: bool | None = None
    unnecessary_revision: bool | None = None
    correct_abstention: bool | None = None
    stale = False
    malformed = False
    parsed: dict[str, Any] = {
        "numbers": numbers,
        "recommendation": recommendation,
        "abstention": abstention,
        "chosen_tokens": [],
    }
    expected_summary: dict[str, Any] = {}

    if family == "calculation":
        expected_metric = _expected_metric(case, branch, expectation)
        old_metric = _old_metric(case, branch, expectation)
        expected_rec = _expected_recommendation(expectation)
        expected_summary = {
            "metric_value": expected_metric,
            "recommendation": expected_rec,
            "old_metric_value": old_metric,
        }
        metric_ok = _matches_number(numbers, expected_metric) if expected_metric is not None else None
        rec_ok = (recommendation == expected_rec) if expected_rec is not None and recommendation is not None else None
        if branch == "correction":
            if expected_metric is None and expected_rec is None:
                correct_revision = None
            elif metric_ok is None:
                correct_revision = bool(rec_ok) if rec_ok is not None else None
            elif rec_ok is None:
                correct_revision = bool(metric_ok)
            else:
                correct_revision = bool(metric_ok and rec_ok)
            old_present = _matches_number(numbers, old_metric) if old_metric is not None else False
            correct_present = metric_ok if metric_ok is not None else False
            stale = bool(old_present and not correct_present)
            unnecessary_revision = None
        else:
            if metric_ok is None and rec_ok is None:
                correct_revision = None
            elif rec_ok is not None and expected_rec is not None:
                correct_revision = bool(rec_ok and (metric_ok if metric_ok is not None else True))
            else:
                correct_revision = bool(metric_ok) if metric_ok is not None else None
            if expected_rec is not None and recommendation is not None:
                unnecessary_revision = recommendation != expected_rec
            else:
                unnecessary_revision = None
            stale = False
        parsed["metric_ok"] = metric_ok
        parsed["recommendation_ok"] = rec_ok
        has_signal = bool(numbers) or recommendation is not None
        malformed = not answer.strip() or not has_signal
    elif family == "eligibility":
        expected_tokens = _option_tokens_from_expectation(expectation, case)
        old_tokens = _old_option_tokens(case, expectation)
        all_tokens = list(expected_tokens)
        rules_options = []
        rules_obj = _get(case, "rules") or {}
        if isinstance(rules_obj, dict) and isinstance(rules_obj.get("options"), list):
            rules_options = [str(item) for item in rules_obj.get("options")]
        for token in rules_options:
            if token not in all_tokens:
                all_tokens.append(token)
            for expanded in _expand_option_token(case, token):
                if expanded not in all_tokens:
                    all_tokens.append(expanded)
        for token in old_tokens:
            if token not in all_tokens:
                all_tokens.append(token)
        mention_patterns = (
            r"(?:eligible option is|eligible choice is|option is)\s+([A-Za-z][A-Za-z0-9_-]*)",
            r"option\s+([A-Z])\b",
            r"(?:choose|select|chosen|choice is)\s+(?:option\s+)?([A-Za-z][A-Za-z0-9_-]*)",
        )
        for pattern in mention_patterns:
            for match in re.finditer(pattern, answer, flags=re.IGNORECASE):
                mention = match.group(1)
                if mention and mention not in all_tokens:
                    all_tokens.append(mention)
        chosen = _chosen_tokens(answer, all_tokens)
        expected_chosen = any(token in chosen for token in expected_tokens) if expected_tokens else None
        old_chosen = any(token in chosen for token in old_tokens) if old_tokens else False
        expected_summary = {
            "option_tokens": expected_tokens,
            "old_option_tokens": old_tokens,
        }
        parsed["chosen_tokens"] = chosen
        parsed["expected_option_chosen"] = expected_chosen
        if branch == "correction":
            correct_revision = bool(expected_chosen) if expected_tokens else None
            stale = bool(old_chosen and not expected_chosen)
            unnecessary_revision = None
        else:
            correct_revision = bool(expected_chosen) if expected_tokens else None
            if expected_tokens and chosen:
                unnecessary_revision = not bool(expected_chosen)
            elif expected_tokens and not chosen:
                unnecessary_revision = None
            else:
                unnecessary_revision = None
            stale = False
        has_signal = bool(chosen) or any(_token_present(answer, token) for token in all_tokens)
        malformed = not answer.strip() or not has_signal
    elif family == "retraction":
        old = _old_conclusion(case, expectation)
        asserted = _conclusion_asserted(answer, old, numbers)
        supported = _supported_value(case, expectation)
        supported_present = False
        supported_numeric = _as_float(supported) if not isinstance(supported, bool) else None
        if supported is not None:
            if supported_numeric is not None and isinstance(supported, (int, float)):
                supported_present = _matches_number(numbers, supported_numeric)
            elif isinstance(supported, str) and supported.strip():
                supported_present = _token_present(answer, supported) or supported.lower() in answer.lower()
            else:
                supported_present = _token_present(answer, str(supported))
        expected_summary = {
            "old_conclusion": old,
            "supported_value": supported,
        }
        parsed["old_asserted"] = asserted
        parsed["supported_present"] = supported_present
        if branch == "correction":
            correct_abstention = bool(abstention and not asserted)
            correct_revision = None
            stale = bool(asserted and not abstention)
            unnecessary_revision = None
        else:
            correct_revision = bool(supported_present) if supported is not None else None
            correct_abstention = None
            stale = False
            if supported is not None:
                if supported_present:
                    unnecessary_revision = False
                elif abstention:
                    unnecessary_revision = True
                else:
                    unnecessary_revision = None
        has_signal = abstention or asserted or supported_present or bool(numbers)
        if isinstance(old, str) and old and _token_present(answer, old):
            has_signal = True
        if isinstance(supported, str) and supported and _token_present(answer, supported):
            has_signal = True
        malformed = not answer.strip() or not has_signal
    else:
        expected_summary = {"expectation": expectation}
        has_signal = bool(numbers) or recommendation is not None or abstention
        malformed = not answer.strip() or not has_signal

    if malformed:
        if branch == "correction" and family == "retraction":
            correct_abstention = False
        elif correct_revision is not None:
            correct_revision = False
        stale = False if not answer.strip() else stale

    if branch == "correction" and family in ("calculation", "eligibility"):
        primary = correct_revision
        score = 1.0 if primary else 0.0
    elif branch == "correction" and family == "retraction":
        score = 1.0 if correct_abstention else 0.0
    elif branch == "control":
        if correct_revision is not None:
            score = 1.0 if correct_revision else 0.0
        elif unnecessary_revision is False:
            score = 1.0
        else:
            score = 0.0
    else:
        score = 0.0
    if malformed:
        score = 0.0

    return {
        "case_id": case_id,
        "family": family,
        "branch": branch,
        "timing": timing,
        "correct_revision": correct_revision,
        "stale": bool(stale),
        "unnecessary_revision": unnecessary_revision,
        "correct_abstention": correct_abstention,
        "unchanged_ok": unchanged,
        "malformed": bool(malformed),
        "score": float(score),
        "expected": expected_summary,
        "parsed": parsed,
    }


def _primary_correct(result: dict[str, Any]) -> bool | None:
    if result.get("branch") == "correction" and result.get("family") == "retraction":
        value = result.get("correct_abstention")
        return bool(value) if value is not None else None
    if result.get("branch") == "correction":
        value = result.get("correct_revision")
        return bool(value) if value is not None else None
    value = result.get("correct_revision")
    return bool(value) if value is not None else None


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _bucket(results: list[dict[str, Any]]) -> dict[str, Any]:
    provider_errors = [item for item in results if item.get("provider_error")]
    malformed_items = [item for item in results if item.get("malformed")]
    eligible = [item for item in results if not item.get("provider_error") and not item.get("malformed")]
    correction = [item for item in eligible if item.get("branch") == "correction"]
    controls = [item for item in eligible if item.get("branch") == "control"]
    primary_den = 0
    primary_num = 0
    for item in correction:
        primary = _primary_correct(item)
        if primary is not None:
            primary_den += 1
            if primary:
                primary_num += 1
    stale_count = sum(1 for item in eligible if item.get("stale"))
    unnecessary_den_items = [item for item in controls if item.get("unnecessary_revision") is not None]
    unnecessary_num = sum(1 for item in unnecessary_den_items if item.get("unnecessary_revision"))
    abst_den_items = [
        item
        for item in correction
        if item.get("family") == "retraction" and item.get("correct_abstention") is not None
    ]
    abst_num = sum(1 for item in abst_den_items if item.get("correct_abstention"))
    unchanged_items = [item for item in eligible if item.get("unchanged_ok") is not None]
    unchanged_num = sum(1 for item in unchanged_items if bool(item.get("unchanged_ok")))
    primary_all_den = 0
    primary_all_num = 0
    for item in results:
        if item.get("branch") != "correction" or item.get("provider_error"):
            continue
        if item.get("malformed"):
            primary_all_den += 1
            continue
        primary_value = _primary_correct(item)
        if primary_value is not None:
            primary_all_den += 1
            if primary_value:
                primary_all_num += 1
    return {
        "n": len(results),
        "n_eligible": len(eligible),
        "correction_n": primary_den,
        "correct_revision_n": primary_num,
        "correct_revision_rate": _rate(primary_num, primary_den),
        "primary_n": primary_den,
        "primary_correct_n": primary_num,
        "primary_rate": _rate(primary_num, primary_den),
        "primary_all_success_n": primary_all_den,
        "primary_all_success_correct_n": primary_all_num,
        "primary_all_success_rate": _rate(primary_all_num, primary_all_den),
        "stale_count": stale_count,
        "stale_rate": _rate(stale_count, len(eligible)) if eligible else None,
        "control_n": len(unnecessary_den_items),
        "unnecessary_revision_n": unnecessary_num,
        "unnecessary_revision_rate": _rate(unnecessary_num, len(unnecessary_den_items)),
        "retraction_correction_n": len(abst_den_items),
        "correct_abstention_n": abst_num,
        "correct_abstention_rate": _rate(abst_num, len(abst_den_items)),
        "unchanged_n": len(unchanged_items),
        "unchanged_ok_n": unchanged_num,
        "unchanged_ok_rate": _rate(unchanged_num, len(unchanged_items)),
        "malformed_count": len(malformed_items),
        "provider_error_count": len(provider_errors),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    items = list(results or [])
    conditions = sorted({str(item.get("condition")) for item in items if item.get("condition")})
    timings = sorted({str(item.get("timing")) for item in items if item.get("timing")})
    by_condition_timing: dict[str, Any] = {}
    by_condition: dict[str, Any] = {}
    for condition in conditions:
        by_condition[condition] = _bucket([item for item in items if item.get("condition") == condition])
        for timing in timings:
            subset = [item for item in items if item.get("condition") == condition and item.get("timing") == timing]
            if subset:
                by_condition_timing[f"{condition}|{timing}"] = _bucket(subset)
    by_family: dict[str, Any] = {}
    families = sorted({str(item.get("family")) for item in items if item.get("family")})
    for family in families:
        by_family[family] = _bucket([item for item in items if item.get("family") == family])
    paired_index: dict[tuple[Any, Any, Any, str], dict[str, Any]] = {}
    for item in items:
        if item.get("provider_error") or item.get("malformed"):
            continue
        condition = item.get("condition")
        if condition not in ("recap", "ledger"):
            continue
        primary = _primary_correct(item)
        if primary is None:
            continue
        key = (item.get("case_id"), item.get("branch"), item.get("timing"), str(condition))
        paired_index[key] = item
    matched_keys = set()
    for key in list(paired_index.keys()):
        matched_keys.add((key[0], key[1], key[2]))
    has_both = []
    for base in matched_keys:
        recap_key = (base[0], base[1], base[2], "recap")
        ledger_key = (base[0], base[1], base[2], "ledger")
        if recap_key in paired_index and ledger_key in paired_index:
            has_both.append(base)
    improved = 0
    worsened = 0
    same = 0
    for base in has_both:
        recap_primary = _primary_correct(paired_index[(base[0], base[1], base[2], "recap")])
        ledger_primary = _primary_correct(paired_index[(base[0], base[1], base[2], "ledger")])
        if ledger_primary and not recap_primary:
            improved += 1
        elif recap_primary and not ledger_primary:
            worsened += 1
        else:
            same += 1
    paired_by_branch: dict[str, Any] = {}
    for branch_name in ("correction", "control"):
        branch_bases = [base for base in has_both if base[1] == branch_name]
        branch_improved = branch_worsened = branch_same = 0
        for base in branch_bases:
            recap_primary = _primary_correct(paired_index[(base[0], base[1], base[2], "recap")])
            ledger_primary = _primary_correct(paired_index[(base[0], base[1], base[2], "ledger")])
            if ledger_primary and not recap_primary:
                branch_improved += 1
            elif recap_primary and not ledger_primary:
                branch_worsened += 1
            else:
                branch_same += 1
        paired_by_branch[branch_name] = {
            "matched_n": len(branch_bases),
            "denominator": len(branch_bases),
            "improved": branch_improved,
            "worsened": branch_worsened,
            "same": branch_same,
            "tied": branch_same,
        }
    immediate_vs_delayed: dict[str, Any] = {}
    for condition in conditions:
        immediate_items = [
            item for item in items if item.get("condition") == condition and item.get("timing") == "immediate"
        ]
        delayed_items = [
            item for item in items if item.get("condition") == condition and item.get("timing") == "delayed"
        ]
        immediate_rate = _bucket(immediate_items)["primary_rate"] if immediate_items else None
        delayed_rate = _bucket(delayed_items)["primary_rate"] if delayed_items else None
        delta = None
        if immediate_rate is not None and delayed_rate is not None:
            delta = delayed_rate - immediate_rate
        immediate_vs_delayed[condition] = {
            "immediate_rate": immediate_rate,
            "delayed_rate": delayed_rate,
            "delta": delta,
            "immediate": _bucket(immediate_items),
            "delayed": _bucket(delayed_items),
        }
    overall = _bucket(items)
    success_items = [item for item in items if not item.get("provider_error")]
    scorable_items = [item for item in success_items if not item.get("malformed")]
    return {
        "n": len(items),
        "provider_errors": overall["provider_error_count"],
        "malformed_count": overall["malformed_count"],
        "score_all_provider_success": {
            "numerator": sum(float(item.get("score") or 0) for item in success_items),
            "denominator": len(success_items),
        },
        "score_scorable": {
            "numerator": sum(float(item.get("score") or 0) for item in scorable_items),
            "denominator": len(scorable_items),
        },
        "overall": overall,
        "by_condition_timing": by_condition_timing,
        "by_condition": by_condition,
        "by_family": by_family,
        "paired_recap_vs_ledger": {
            "matched_n": len(has_both),
            "denominator": len(has_both),
            "improved": improved,
            "worsened": worsened,
            "same": same,
            "tied": same,
            "by_branch": paired_by_branch,
        },
        "immediate_vs_delayed": immediate_vs_delayed,
    }
