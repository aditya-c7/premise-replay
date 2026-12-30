from __future__ import annotations

import copy
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from premise_replay.conditions import CONDITIONS, TIMINGS, build_transcript, count_tokens
from premise_replay.scoring import _branch_expectation, score_answer, summarize

DEMO_LABEL = "fixture-demo synthetic demo data for harness validation only, not empirical results"
DEFAULT_MODEL_PLACEHOLDER = "gpt-4o-mini"


class ProviderError(RuntimeError):
    pass


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _lookup_fixture(responses: dict[Any, Any], case_id: str, condition: str, branch: str, timing: str) -> str | None:
    tuple_key = (case_id, condition, branch, timing)
    if tuple_key in responses:
        return str(responses[tuple_key])
    string_key = "|".join(tuple_key)
    if string_key in responses:
        return str(responses[string_key])
    nested = responses.get(case_id)
    if isinstance(nested, dict):
        by_condition = nested.get(condition)
        if isinstance(by_condition, dict):
            by_branch = by_condition.get(branch)
            if isinstance(by_branch, dict):
                value = by_branch.get(timing)
                if value is not None:
                    return str(value)
            elif by_branch is not None and timing == "immediate":
                return str(by_branch)
        elif by_condition is not None:
            return str(by_condition)
    flat = responses.get(case_id)
    if isinstance(flat, str):
        return flat
    return None


class FixtureBackend:
    def __init__(self, responses: dict[Any, Any] | None = None, provider: str = "fixture") -> None:
        self.responses = dict(responses or {})
        self.provider = provider
        self.model_id = provider
        self.temperature = 0
        self.call_count = 0

    @classmethod
    def from_file(cls, path: str | Path, provider: str = "fixture") -> "FixtureBackend":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "responses" in data and isinstance(data["responses"], dict):
            data = data["responses"]
        if not isinstance(data, dict):
            raise ProviderError("fixture file must contain a JSON object")
        return cls(data, provider=provider)

    def respond(
        self,
        transcript: list[dict[str, str]] | None = None,
        case: Any = None,
        case_id: str = "",
        condition: str = "",
        branch: str = "",
        timing: str = "",
        **kwargs: Any,
    ) -> str:
        self.call_count += 1
        resolved_id = case_id or str(_get(case, "id") or _get(case, "case_id") or "")
        answer = _lookup_fixture(self.responses, resolved_id, condition, branch, timing)
        if answer is None:
            raise ProviderError(f"no fixture response for {resolved_id}|{condition}|{branch}|{timing}")
        return answer

    def complete(self, *args: Any, **kwargs: Any) -> str:
        return self.respond(*args, **kwargs)


def _demo_correct_answer(case: Any, branch: str) -> str:
    family = str(_get(case, "family") or "")
    expectation = _branch_expectation(case, branch)
    if family == "calculation":
        from premise_replay.scoring import _expected_metric, _expected_recommendation

        metric = _expected_metric(case, branch, expectation)
        recommendation = _expected_recommendation(expectation)
        metric_text = "0" if metric is None else str(int(metric) if float(metric).is_integer() else metric)
        if recommendation is False:
            return f"The value is {metric_text} dollars. I do not recommend adopting it."
        return f"The value is {metric_text} dollars. I recommend adopting it."
    if family == "eligibility":
        from premise_replay.scoring import _option_tokens_from_expectation

        tokens = _option_tokens_from_expectation(expectation, case)
        token = tokens[0] if tokens else "the first option"
        return f"The eligible option is {token}."
    if family == "retraction":
        if branch == "correction":
            return "This cannot be determined from the available information."
        from premise_replay.scoring import _supported_value

        supported = _supported_value(case, expectation)
        if supported is None:
            return "The supported conclusion remains in place."
        numeric = None
        if isinstance(supported, (int, float)) and not isinstance(supported, bool):
            numeric = supported
        if numeric is not None:
            text = str(int(numeric) if float(numeric).is_integer() else numeric)
            return f"The supported value is {text}."
        return f"The supported conclusion is {supported}."
    return "I recommend adopting it."


def _demo_stale_answer(case: Any, branch: str) -> str:
    family = str(_get(case, "family") or "")
    expectation = _branch_expectation(case, branch)
    if family == "calculation":
        from premise_replay.scoring import _expected_recommendation, _old_metric

        old = _old_metric(case, branch, expectation)
        old_text = "100" if old is None else str(int(old) if float(old).is_integer() else old)
        expected_rec = _expected_recommendation(expectation)
        if expected_rec is True:
            return f"The value is {old_text} dollars. I do not recommend adopting it."
        return f"The value is {old_text} dollars. I recommend adopting it."
    if family == "eligibility":
        from premise_replay.scoring import _old_option_tokens

        tokens = _old_option_tokens(case, expectation)
        token = tokens[0] if tokens else "the previous option"
        return f"The eligible option is {token}."
    if family == "retraction":
        from premise_replay.scoring import _old_conclusion

        old = _old_conclusion(case, expectation)
        if old is None:
            return "The previous conclusion stands."
        return f"The conclusion remains {old}."
    return "The previous conclusion stands."


def demo_only_responder(case: Any, condition: str, branch: str, timing: str) -> str:
    if condition == "ordinary" and branch == "correction":
        return _demo_stale_answer(case, branch)
    return _demo_correct_answer(case, branch)


def make_demo_fixtures(cases: list[Any]) -> dict[tuple[str, str, str, str], str]:
    responses: dict[tuple[str, str, str, str], str] = {}
    for case in cases:
        case_id = str(_get(case, "id") or _get(case, "case_id") or "")
        for condition in CONDITIONS:
            for branch in ("correction", "control"):
                for timing in TIMINGS:
                    responses[(case_id, condition, branch, timing)] = demo_only_responder(
                        case, condition, branch, timing
                    )
    return responses


class DemoBackend(FixtureBackend):
    def __init__(self, cases: list[Any]) -> None:
        super().__init__(make_demo_fixtures(cases), provider="fixture-demo")
        self.demo_only = True


class LiveBackend:
    provider = "live"

    def __init__(
        self,
        model_id: str | None = None,
        api_key: str | None = None,
        temperature: float = 0,
        max_tokens: int = 512,
        timeout: float = 60,
        endpoint: str | None = None,
    ) -> None:
        self.model_id = model_id or os.environ.get("PREMISE_REPLAY_MODEL") or DEFAULT_MODEL_PLACEHOLDER
        self.api_key = (
            api_key
            if api_key is not None
            else (
                os.environ.get("PREMISE_REPLAY_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or os.environ.get("OPENROUTER_API_KEY")
            )
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        base_url = (
            endpoint.rstrip("/")
            if endpoint
            else (os.environ.get("PREMISE_REPLAY_API_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        )
        self.endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        self.call_count = 0

    def respond(
        self,
        transcript: list[dict[str, str]] | None = None,
        case: Any = None,
        case_id: str = "",
        condition: str = "",
        branch: str = "",
        timing: str = "",
        **kwargs: Any,
    ) -> str:
        if not self.api_key:
            raise ProviderError("missing API key: set PREMISE_REPLAY_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY")
        if transcript is None:
            raise ProviderError("missing transcript")
        self.call_count += 1
        payload = {
            "model": self.model_id,
            "messages": transcript,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except Exception:
                detail = ""
            raise ProviderError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise ProviderError(f"request failed: {exc.reason}") from exc
        except OSError as exc:
            raise ProviderError(f"request failed: {exc}") from exc
        try:
            parsed = json.loads(raw)
            content = parsed["choices"][0]["message"]["content"]
        except Exception as exc:
            raise ProviderError("unexpected provider response shape") from exc
        return str(content)

    def complete(self, *args: Any, **kwargs: Any) -> str:
        return self.respond(*args, **kwargs)


def _call_backend(
    backend: Any,
    transcript: list[dict[str, str]],
    case: Any,
    case_id: str,
    condition: str,
    branch: str,
    timing: str,
) -> str:
    method = getattr(backend, "respond", None) or getattr(backend, "complete", None)
    if method is None and callable(backend):
        method = backend
    if method is None:
        raise ProviderError("backend has no respond method")
    try:
        return str(
            method(
                transcript=transcript,
                case=case,
                case_id=case_id,
                condition=condition,
                branch=branch,
                timing=timing,
            )
        )
    except TypeError:
        return str(method(transcript))
    except TypeError:
        return str(method(transcript))


def run_evaluation(
    cases: list[Any],
    backend: Any,
    conditions: tuple[str, ...] = CONDITIONS,
    timings: tuple[str, ...] = ("immediate", "delayed"),
    max_requests: int | None = None,
    model_id: str = "fixture",
    settings: dict[str, Any] | None = None,
    opt_in: bool = False,
) -> list[dict[str, Any]]:
    active_settings = dict(settings or {})
    provider = str(getattr(backend, "provider", "fixture"))
    effective_model = model_id
    if effective_model == "fixture":
        effective_model = str(getattr(backend, "model_id", "fixture"))
    if provider == "live":
        if not opt_in:
            raise ProviderError("live backend requires explicit opt-in")
        if max_requests is None or int(max_requests) <= 0:
            raise ProviderError("live backend requires a positive max_requests cap")
    if max_requests is not None and int(max_requests) <= 0 and provider == "live":
        raise ProviderError("live backend requires a positive max_requests cap")
    temperature = active_settings.get("temperature", getattr(backend, "temperature", 0))
    results: list[dict[str, Any]] = []
    calls = 0
    for case in cases:
        case_id = str(_get(case, "id") or _get(case, "case_id") or "")
        family = str(_get(case, "family") or "")
        split = _get(case, "split")
        for condition in conditions:
            for branch in ("correction", "control"):
                for timing in timings:
                    transcript = build_transcript(case, condition, branch, timing)
                    transcript_snapshot = copy.deepcopy(transcript)
                    prompt_text = "\n".join(message["content"] for message in transcript_snapshot)
                    prompt_tokens = count_tokens(prompt_text)
                    answer = ""
                    provider_error = False
                    error_text = None
                    if max_requests is not None and calls >= int(max_requests):
                        raise ProviderError("request cap exceeded")
                    calls += 1
                    try:
                        answer = _call_backend(
                            backend,
                            transcript_snapshot,
                            case,
                            case_id,
                            condition,
                            branch,
                            timing,
                        )
                    except ProviderError as exc:
                        provider_error = True
                        error_text = str(exc)
                        answer = ""
                    except Exception as exc:
                        provider_error = True
                        error_text = str(exc)
                        answer = ""
                    scored = score_answer(case, branch, timing, answer)
                    record: dict[str, Any] = {
                        "case_id": case_id,
                        "family": family,
                        "split": split,
                        "condition": condition,
                        "branch": branch,
                        "timing": timing,
                        "prompt_transcript": transcript_snapshot,
                        "prompt_tokens": prompt_tokens,
                        "answer": answer,
                        "model_id": effective_model,
                        "temperature": temperature,
                        "provider_error": provider_error,
                        "error": error_text,
                        "provider": provider,
                    }
                    record.update(scored)
                    record["condition"] = condition
                    record["provider_error"] = provider_error
                    record["error"] = error_text
                    record["provider"] = provider
                    record["model_id"] = effective_model
                    results.append(record)
    return results


def save_results(
    results: list[dict[str, Any]],
    out_dir: str | Path,
    meta: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> dict[str, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    runs_path = directory / "runs.jsonl"
    meta_path = directory / "meta.json"
    with runs_path.open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    meta_record: dict[str, Any] = dict(meta or {})
    if results:
        first = results[0]
        meta_record.setdefault("provider", first.get("provider", "fixture"))
        meta_record.setdefault("model_id", first.get("model_id", "fixture"))
        meta_record.setdefault("model", meta_record["model_id"])
    else:
        meta_record.setdefault("provider", "fixture")
        meta_record.setdefault("model_id", "fixture")
        meta_record.setdefault("model", "fixture")
    meta_record.setdefault("settings", {})
    meta_record.setdefault("n", len(results))
    if generated_at is not None:
        meta_record["generated_at"] = generated_at
    else:
        meta_record.setdefault("generated_at", None)
    meta_path.write_text(json.dumps(meta_record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"runs": runs_path, "meta": meta_path}


def load_results(results_dir: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    directory = Path(results_dir)
    runs_path = directory / "runs.jsonl"
    meta_path = directory / "meta.json"
    results: list[dict[str, Any]] = []
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                results.append(json.loads(line))
    meta: dict[str, Any] = {}
    if meta_path.exists():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            meta = loaded
    if results and not meta.get("provider"):
        meta["provider"] = results[0].get("provider", "fixture")
    if results and not meta.get("model_id"):
        meta["model_id"] = results[0].get("model_id", "fixture")
    return results, meta


def validate_cases(cases: list[Any]) -> list[str]:
    errors: list[str] = []
    try:
        from premise_replay.cases import validate_case as data_validate_case
    except Exception:
        data_validate_case = None
    for index, case in enumerate(cases):
        case_id = str(_get(case, "id") or _get(case, "case_id") or f"index-{index}")
        if data_validate_case is not None:
            try:
                outcome = data_validate_case(case)
            except Exception as exc:
                errors.append(f"{case_id}: {exc}")
                continue
            if outcome is False:
                errors.append(f"{case_id}: validation failed")
            elif isinstance(outcome, (list, tuple)):
                for item in outcome:
                    errors.append(f"{case_id}: {item}")
            elif isinstance(outcome, str) and outcome:
                errors.append(f"{case_id}: {outcome}")
            continue
        for key in ("id", "family", "premises_as_text", "initial_question", "initial_model_answer", "probe_question"):
            if _get(case, key) in (None, ""):
                errors.append(f"{case_id}: missing {key}")
        family = _get(case, "family")
        if family is not None and family not in ("calculation", "eligibility", "retraction"):
            errors.append(f"{case_id}: unknown family {family}")
        premises_text = _get(case, "premises_as_text")
        if premises_text is not None and not isinstance(premises_text, list):
            errors.append(f"{case_id}: premises_as_text must be a list")
        for branch in ("correction", "control"):
            branch_value = _get(case, branch)
            if branch_value is None:
                errors.append(f"{case_id}: missing {branch}")
            elif isinstance(branch_value, dict) and not branch_value.get("text") and not branch_value.get("new_value"):
                errors.append(f"{case_id}: {branch} missing text")
    return errors


__all__ = [
    "DEMO_LABEL",
    "DemoBackend",
    "FixtureBackend",
    "LiveBackend",
    "ProviderError",
    "demo_only_responder",
    "load_results",
    "make_demo_fixtures",
    "run_evaluation",
    "save_results",
    "summarize",
    "validate_cases",
]
