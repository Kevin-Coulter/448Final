"""Small Anthropic Messages adapter used by the shared controller.

The transport is injectable so the complete tool-use loop can be verified
without an API key or a network request. Credentials are accepted by the
controller-side adapter only; they are never included in prompts, tool input,
worker mounts, or event payloads.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .tools import TOOL_DOCUMENTATION


DEFAULT_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_PRICING = {"input_usd_per_million": 1.0, "output_usd_per_million": 5.0}
PILOT_ALLOCATION_USD = 7.83
DEMO_RESERVE_USD = 2.00


STAGE_ACTIONS: dict[str, dict[str, Any]] = {
    "baseline.inspect": {"required": ["action"], "description": "{\"action\": \"continue\"}"},
    "baseline.execute": {"required_any": ["code", "execution_id"], "description": "{\"code\": \"...\"} for a new execution, or {\"execution_id\": \"successful-current-attempt-id\"} when execute_python already produced the complete result."},
    "baseline.submit_provisional": {"required_any": ["execution_id", "from_execution"], "description": "{\"execution_id\": \"successful-current-attempt-id\"}"},
    "baseline.self_check": {"required": ["code"], "description": "{\"code\": \"...\"}"},
    "baseline.submit_final": {"required_any": ["execution_id", "from_execution"], "description": "{\"execution_id\": \"successful-current-attempt-id\"}"},
    "team.analyst_plan": {"required": ["plan"], "description": "{\"plan\": {\"goal\": \"...\", \"steps\": [\"...\"], \"output_format\": \"...\"}}"},
    "team.programmer_execute": {"required_any": ["code", "execution_id"], "description": "{\"code\": \"...\"} for a new execution, or {\"execution_id\": \"successful-current-attempt-id\"} when execute_python already produced the complete result."},
    "team.programmer_submit_provisional": {"required_any": ["execution_id", "from_execution"], "description": "{\"execution_id\": \"successful-programmer-execution-id\"}"},
    "team.reviewer_before_disclosure": {"required": ["independent_check"], "description": "{\"independent_check\": \"...\"}"},
    "team.reviewer_compare": {"required": ["independent_execution_id", "candidate_execution_id", "matches", "explanation"], "description": "Compare the two saved public candidates directly; do not run Python. Set matches to a boolean, cite both execution IDs, and explain any discrepancy. If they disagree, identify the candidate supported by the executed evidence."},
    "team.reviewer_execute": {"required": ["code"], "description": "{\"code\": \"...\"}"},
    "team.reviewer_verdict": {"required": ["decision"], "description": "{\"decision\": \"approve\"|\"request_correction\"}"},
    "team.correction": {"required_any": ["code", "execution_id"], "description": "{\"code\": \"...\"} for a new execution, or {\"execution_id\": \"successful-current-attempt-id\"} when execute_python already produced the complete result."},
    "team.submit_corrected": {"required_any": ["execution_id", "from_execution"], "description": "{\"execution_id\": \"successful-current-attempt-id\"}"},
    "team.reviewer_final_check": {"required": ["code"], "description": "{\"code\": \"...\"}"},
    "team.reviewer_final_verdict": {"required": ["decision"], "description": "{\"decision\": \"approve\"|\"request_correction\"}"},
}

STAGE_ACTION_TOOL_NAMES = {stage: f"complete_{stage.replace('.', '_')}" for stage in STAGE_ACTIONS}


def _schema_summary(schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    return {
        "type": schema.get("type") if isinstance(schema, dict) else None,
        "required": list(schema.get("required", [])) if isinstance(schema, dict) else [],
        "property_types": {name: value.get("type") for name, value in properties.items() if isinstance(value, dict)},
        "has_anyOf": bool(isinstance(schema, dict) and schema.get("anyOf")),
        "anyOf_required": [list(item.get("required", [])) for item in schema.get("anyOf", []) if isinstance(item, dict)] if isinstance(schema, dict) else [],
    }


def _content_summary(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "length": len(content)}]
    if not isinstance(content, list):
        return [{"type": type(content).__name__}]
    summary = []
    for block in content:
        if not isinstance(block, dict):
            summary.append({"type": type(block).__name__})
            continue
        item = {"type": block.get("type")}
        for key in ("id", "name", "tool_use_id"):
            if key in block:
                item[key] = block[key]
        if isinstance(block.get("input"), dict):
            item["input_keys"] = sorted(block["input"])
        if "content" in block:
            item["content"] = _content_summary(block["content"])
        summary.append(item)
    return summary


def summarize_provider_request(payload: dict[str, Any], *, stage: str, request_number: int) -> dict[str, Any]:
    """Return request structure without prompt values, credentials, or headers."""
    return {
        "stage": stage,
        "request_number": request_number,
        "model": payload.get("model"),
        "max_tokens": payload.get("max_tokens"),
        "system": {"present": isinstance(payload.get("system"), str), "length": len(payload.get("system", "")) if isinstance(payload.get("system"), str) else 0},
        "tool_choice": payload.get("tool_choice"),
        "tools": [{"name": tool.get("name"), "input_schema": _schema_summary(tool.get("input_schema", {}))} for tool in payload.get("tools", [])],
        "messages": [{"index": index, "role": message.get("role"), "content": _content_summary(message.get("content"))} for index, message in enumerate(payload.get("messages", []))],
    }


def _header_value(headers: Any, *names: str) -> str | None:
    if headers is None:
        return None
    for name in names:
        value = headers.get(name) if hasattr(headers, "get") else None
        if value:
            return str(value)
    return None


def summarize_provider_error(exc: urllib.error.HTTPError, request: dict[str, Any]) -> dict[str, Any]:
    """Extract the provider error body and request ID without retaining headers."""
    body: Any = None
    try:
        raw = exc.read(64_000)
        decoded = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        body = json.loads(decoded) if decoded else None
    except Exception:
        body = None
    provider_error = body.get("error", {}) if isinstance(body, dict) else {}
    if not isinstance(provider_error, dict):
        provider_error = {}
    request_id = _header_value(getattr(exc, "headers", None), "request-id", "x-request-id", "anthropic-request-id")
    request_id = request_id or (body.get("request_id") if isinstance(body, dict) else None)
    return {
        "http_status": exc.code,
        "provider_request_id": request_id,
        "provider_error_type": provider_error.get("type") if provider_error else None,
        "provider_error_message": provider_error.get("message") if provider_error else None,
        "request": request,
    }


class AnthropicTransport(Protocol):
    def create(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]: ...


class HttpAnthropicTransport:
    def __init__(self, endpoint: str = "https://api.anthropic.com/v1/messages", timeout: float = 60.0) -> None:
        self.endpoint, self.timeout = endpoint, timeout

    def create(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


@dataclass
class SpendingLedger:
    path: Path
    allocation_usd: float = PILOT_ALLOCATION_USD
    demo_reserve_usd: float = DEMO_RESERVE_USD
    pricing: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_PRICING))

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.state = {"allocation_usd": self.allocation_usd, "demo_reserve_usd": self.demo_reserve_usd, "reserved_usd": 0.0, "actual_cost_usd": 0.0, "attempts": []}
            self._save()

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8", newline="\n")

    @property
    def ceiling_usd(self) -> float:
        return float(self.state["allocation_usd"])

    @property
    def spendable_experiment_balance_usd(self) -> float:
        """Remaining experiment allocation; the demo reserve is already excluded."""
        return max(0.0, self.ceiling_usd - float(self.state["actual_cost_usd"]) - float(self.state["reserved_usd"]))

    def display_state(self) -> dict[str, Any]:
        """Return ledger state with the separately tracked spendable balance."""
        displayed = json.loads(json.dumps(self.state))
        displayed["spendable_experiment_balance_usd"] = self.spendable_experiment_balance_usd
        return displayed

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.pricing["input_usd_per_million"] / 1_000_000 + output_tokens * self.pricing["output_usd_per_million"] / 1_000_000

    def reserve(self, amount: float) -> str:
        if amount > self.spendable_experiment_balance_usd + 1e-12:
            raise BudgetExhausted(f"budget exhausted before request; needed ${amount:.6f}")
        token = uuid.uuid4().hex
        self.state["reserved_usd"] += amount
        self.state["attempts"].append({"reservation_id": token, "reserved_usd": amount, "status": "reserved"})
        self._save()
        return token

    def settle(self, reservation_id: str, *, input_tokens: int, output_tokens: int, model_calls: int, stop_reason: str, interrupted: bool = False, provider_rejected: bool = False) -> dict[str, Any]:
        attempt = next(item for item in self.state["attempts"] if item["reservation_id"] == reservation_id)
        actual = self.estimate(input_tokens, output_tokens)
        if interrupted:
            actual = max(actual, float(attempt["reserved_usd"]))
        self.state["reserved_usd"] -= attempt["reserved_usd"]
        self.state["actual_cost_usd"] += actual
        attempt.update({"input_tokens": input_tokens, "output_tokens": output_tokens, "model_calls": model_calls, "estimated_usd": actual, "stop_reason": stop_reason, "status": "rejected_conservative" if provider_rejected else ("interrupted" if interrupted else "settled")})
        if provider_rejected:
            attempt.update({"provider_reported_usage": None, "usage_basis": "conservative_estimate", "conservative_estimate_usd": actual, "estimated_input_tokens": input_tokens, "estimated_output_tokens_ceiling": output_tokens})
        else:
            attempt["actual_usage"] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self._save()
        return attempt

    def reject_provider_request(self, reservation_id: str, *, http_status: int, reason: str) -> dict[str, Any]:
        """Release a reservation for a provider rejection with no reported usage."""
        attempt = next(item for item in self.state["attempts"] if item["reservation_id"] == reservation_id)
        reserved = float(attempt.get("reserved_usd", 0.0))
        self.state["reserved_usd"] -= reserved
        attempt.update({
            "status": "rejected",
            "provider_http_status": http_status,
            "provider_error": reason,
            "provider_reported_usage": {"input_tokens": 0, "output_tokens": 0, "model_calls": 0},
            "estimated_usd": 0.0,
            "stop_reason": f"http_{http_status}",
        })
        self._save()
        return attempt

    def reconcile_rejected_interruption(self, reservation_id: str, *, http_status: int, reason: str) -> dict[str, Any]:
        """Correct a legacy interruption that is proven to be a zero-usage rejection."""
        attempt = next(item for item in self.state["attempts"] if item["reservation_id"] == reservation_id)
        original_cost = float(attempt.get("estimated_usd", 0.0))
        if attempt.get("status") != "interrupted" or original_cost <= 0:
            return {"status": "not_adjusted", "reservation_id": reservation_id, "original_cost_usd": original_cost}
        self.state["actual_cost_usd"] -= original_cost
        attempt.update({
            "status": "rejected",
            "provider_http_status": http_status,
            "provider_error": reason,
            "provider_reported_usage": {"input_tokens": 0, "output_tokens": 0, "model_calls": 0},
            "reconciled_estimated_usd": 0.0,
            "stop_reason": f"http_{http_status}",
        })
        reconciliation = {
            "type": "provider_rejection_reconciliation",
            "reservation_id": reservation_id,
            "http_status": http_status,
            "original_status": "interrupted",
            "original_recorded_cost_usd": original_cost,
            "adjustment_usd": -original_cost,
            "reconciled_cost_usd": 0.0,
            "reason": reason,
        }
        self.state.setdefault("reconciliations", []).append(reconciliation)
        self._save()
        return reconciliation


class BudgetExhausted(RuntimeError):
    pass


class ModelResponseError(RuntimeError):
    """A model response could not be converted into the requested action."""

    def __init__(self, message: str, *, status: str, stop_reason: str | None, usage: dict[str, Any]) -> None:
        super().__init__(message)
        self.status = status
        self.stop_reason = stop_reason
        self.usage = dict(usage)


def _validate_stage_action(stage: str, action: dict[str, Any]) -> None:
    spec = STAGE_ACTIONS.get(stage)
    if spec is None:
        raise ModelResponseError(f"no action contract is defined for stage {stage}", status="invalid_stage_action", stop_reason="end_turn", usage={})
    if action.get("stage", stage) != stage:
        raise ModelResponseError(f"model returned action for {action.get('stage')!r} while controller expected {stage!r}", status="invalid_stage_action", stop_reason="end_turn", usage={})
    missing = [key for key in spec.get("required", []) if key not in action]
    if missing:
        raise ModelResponseError(f"model action for {stage} is missing: {', '.join(missing)}", status="invalid_stage_action", stop_reason="end_turn", usage={})
    if spec.get("required_any") and not any(key in action for key in spec["required_any"]):
        raise ModelResponseError(f"model action for {stage} requires one of: {', '.join(spec['required_any'])}", status="invalid_stage_action", stop_reason="end_turn", usage={})
    if stage in {"team.reviewer_verdict", "team.reviewer_final_verdict"} and action.get("decision") not in {"approve", "request_correction"}:
        raise ModelResponseError(f"invalid reviewer decision for {stage}", status="invalid_stage_action", stop_reason="end_turn", usage={})
    if stage == "team.reviewer_compare" and not isinstance(action.get("matches"), bool):
        raise ModelResponseError("reviewer comparison matches must be boolean", status="invalid_stage_action", stop_reason="end_turn", usage={})


def _stage_action_tool(stage: str) -> dict[str, Any]:
    spec = STAGE_ACTIONS[stage]
    properties: dict[str, Any] = {}
    for key in spec.get("required", []) + spec.get("required_any", []):
        if key == "code":
            properties[key] = {"type": "string"}
        elif key in {"execution_id", "from_execution", "action", "independent_check"}:
            properties[key] = {"type": "string"}
        elif key in {"independent_execution_id", "candidate_execution_id", "explanation", "issue", "correct_candidate"}:
            properties[key] = {"type": "string"}
        elif key == "matches":
            properties[key] = {"type": "boolean"}
        elif key == "plan":
            properties[key] = {"type": "object", "additionalProperties": True}
        elif key == "decision":
            properties[key] = {"type": "string", "enum": ["approve", "request_correction"]}
        if key == "correct_candidate":
            properties[key] = {"type": "string", "enum": ["programmer", "reviewer", "unclear"]}
    schema: dict[str, Any] = {"type": "object", "properties": properties, "additionalProperties": False}
    if spec.get("required"):
        schema["required"] = spec["required"]
    return {"name": STAGE_ACTION_TOOL_NAMES[stage], "description": f"Complete {stage} with the controller action. {spec['description']}", "input_schema": schema}


def anthropic_tools(stage: str | None = None) -> list[dict[str, Any]]:
    tools = [
        {"name": "inspect_dataset", "description": "Inspect the public flights dataset.", "input_schema": {"type": "object", "properties": {"operation": {"type": "string", "enum": ["profile", "column_summary", "sample"]}, "columns": {"type": "array", "items": {"type": "string"}}, "sample_rows": {"type": "integer"}}, "required": ["operation"]}},
    ]
    if stage not in {"team.reviewer_compare", "team.reviewer_verdict", "team.reviewer_final_verdict"}:
        tools.append({"name": "execute_python", "description": "Execute compact model-written pandas code in the restricted worker. The worker already provides pd, json, and df; do not import modules. Print exactly one bounded JSON candidate or check, with no prose or row-per-record dump.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}})
    if stage in STAGE_ACTIONS:
        tools.append(_stage_action_tool(stage))
    return tools


class AnthropicModelAdapter:
    """Controller-side role adapter with a bounded, stateful Messages loop."""

    def __init__(self, *, api_key: str | None = None, model_id: str = DEFAULT_MODEL, transport: AnthropicTransport | None = None, ledger: SpendingLedger | None = None, max_output_tokens: int = 1200, max_tool_rounds: int = 8) -> None:
        self.api_key = api_key or os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key and isinstance(transport, HttpAnthropicTransport):
            raise ValueError("A Claude credential is required only when constructing the controller-side live adapter")
        self.api_key = self.api_key or "offline-test-credential-not-sent"
        self.model_id, self.transport, self.ledger = model_id, transport or HttpAnthropicTransport(), ledger
        self.max_output_tokens, self.max_tool_rounds = max_output_tokens, max_tool_rounds
        self.histories: dict[str, list[dict[str, Any]]] = {}
        self.last_tool_results: list[dict[str, Any]] = []
        self.last_request_diagnostics: dict[str, Any] | None = None
        self.last_provider_error: dict[str, Any] | None = None
        self.usage = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "actual_cost_usd": 0.0, "stop_reason": None}

    def preflight(self, executor: Any) -> dict[str, Any]:
        backend = getattr(executor, "backend", {"available": False, "reason": "executor has no backend"})
        if not backend.get("available"):
            return {"passed": False, "reason": backend.get("reason", "worker unavailable"), "api_calls": 0}
        result = executor.execute("print({'pandas_ok': bool(df['dest'].notna().any())})")
        passed = result.status == "success" and "pandas_ok" in str(result.actual_output)
        return {"passed": passed, "result": result.as_dict(), "api_calls": 0}

    def next(self, stage: str, context: dict[str, Any] | None = None, tool_dispatch: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, Any]:
        role = (context or {}).get("role", "model")
        history = self.histories.setdefault(role, [])
        public_context = {key: value for key, value in (context or {}).items() if key not in {"key", "private", "score"}}
        spec = STAGE_ACTIONS.get(stage, {"description": "a JSON action defined by the controller"})
        prompt = {"stage": stage, "context": public_context, "instruction": f"Choose only the action valid for this stage: {spec['description']}. Write analysis code yourself when using execute_python. If a successful execution already printed the complete answer/evidence object, return its execution_id at a submit stage instead of copying the result."}
        if "execute_python" in {tool["name"] for tool in anthropic_tools(stage)}:
            # Keep the worker contract in the model's immediate stage prompt,
            # including for the independent reviewer before disclosure.  The
            # same text also remains in the public context for auditability.
            prompt["worker_instruction"] = TOOL_DOCUMENTATION["execute_python"]
        history.append({"role": "user", "content": json.dumps(prompt, ensure_ascii=False)})
        self.last_tool_results = []
        completion_turn_used = False
        for round_number in range(1, self.max_tool_rounds + 1):
            stage_tool_name = STAGE_ACTION_TOOL_NAMES.get(stage)
            payload = {"model": self.model_id, "max_tokens": self.max_output_tokens, "system": "You are a data-science role in a controlled experiment. Use only public context and permitted tools. Never request or infer private scores.", "messages": history, "tools": anthropic_tools(stage), "tool_choice": {"type": "tool", "name": stage_tool_name} if completion_turn_used and stage_tool_name else {"type": "auto"}}
            self.last_request_diagnostics = summarize_provider_request(payload, stage=stage, request_number=round_number)
            input_estimate = max(1, len(json.dumps(payload)) // 4)
            reservation = self.ledger.reserve(self.ledger.estimate(input_estimate, self.max_output_tokens)) if self.ledger else None
            try:
                response = self.transport.create(payload, self.api_key)
            except urllib.error.HTTPError as exc:
                self.last_provider_error = summarize_provider_error(exc, self.last_request_diagnostics)
                if self.ledger and reservation:
                    if exc.code == 401:
                        self.ledger.reject_provider_request(reservation, http_status=exc.code, reason="authentication rejected; provider reported no usage")
                    else:
                        settled = self.ledger.settle(reservation, input_tokens=input_estimate, output_tokens=self.max_output_tokens, model_calls=1, stop_reason=f"http_{exc.code}", interrupted=True, provider_rejected=True)
                        self.last_provider_error["ledger_classification"] = {"status": settled["status"], "conservative_estimate_usd": settled["conservative_estimate_usd"], "provider_reported_usage": settled["provider_reported_usage"]}
                raise
            except Exception:
                if self.ledger and reservation:
                    self.ledger.settle(reservation, input_tokens=input_estimate, output_tokens=self.max_output_tokens, model_calls=1, stop_reason="transport_error", interrupted=True)
                raise
            usage = response.get("usage", {})
            input_tokens = int(usage.get("input_tokens", input_estimate)); output_tokens = int(usage.get("output_tokens", 0))
            stop_reason = response.get("stop_reason", "unknown")
            if self.ledger and reservation:
                settled = self.ledger.settle(reservation, input_tokens=input_tokens, output_tokens=output_tokens, model_calls=1, stop_reason=stop_reason)
                self.usage["actual_cost_usd"] += settled["estimated_usd"]
            self.usage.update({"input_tokens": self.usage["input_tokens"] + input_tokens, "output_tokens": self.usage["output_tokens"] + output_tokens, "model_calls": self.usage["model_calls"] + 1, "stop_reason": stop_reason})
            blocks = response.get("content", [])
            history.append({"role": "assistant", "content": blocks})
            tool_blocks = [block for block in blocks if block.get("type") == "tool_use"]
            if not tool_blocks:
                text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
                try:
                    action = json.loads(text)
                    if not isinstance(action, dict):
                        raise ModelResponseError(f"model returned a non-object action for {stage}", status="invalid_stage_action", stop_reason=stop_reason, usage=self.usage)
                    action["stage"] = action.get("stage", stage)
                    _validate_stage_action(stage, action)
                except (json.JSONDecodeError, ModelResponseError) as exc:
                    if not completion_turn_used and stage_tool_name:
                        completion_turn_used = True
                        history.append({"role": "user", "content": f"The prior response did not complete {stage}. Use the native {stage_tool_name} tool now; do not write prose or a JSON text response."})
                        continue
                    if isinstance(exc, json.JSONDecodeError):
                        status = "truncated_response" if stop_reason == "max_tokens" else "invalid_json_response"
                        raise ModelResponseError(f"model did not return a JSON action for {stage}: {exc}", status=status, stop_reason=stop_reason, usage=self.usage) from exc
                    raise exc
                action["_usage"] = dict(self.usage)
                return action
            if tool_dispatch is None and any(block.get("name") != stage_tool_name for block in tool_blocks):
                raise RuntimeError("model requested a tool but no controller dispatcher was provided")
            observations = []
            stage_action = None
            for block in tool_blocks:
                name, tool_input, tool_id = block.get("name"), block.get("input", {}), block.get("id")
                if name == stage_tool_name:
                    if not isinstance(tool_input, dict):
                        raise ModelResponseError(f"native stage action {name} did not contain an object", status="invalid_stage_action", stop_reason=stop_reason, usage=self.usage)
                    if stage_action is not None:
                        raise ModelResponseError(f"model returned multiple native stage actions for {stage}", status="invalid_stage_action", stop_reason=stop_reason, usage=self.usage)
                    action = dict(tool_input)
                    action["stage"] = stage
                    _validate_stage_action(stage, action)
                    stage_action = action
                    observations.append({"type": "tool_result", "tool_use_id": tool_id, "content": json.dumps({"status": "accepted", "stage": stage})})
                    continue
                if name not in {tool["name"] for tool in anthropic_tools()} or not isinstance(tool_input, dict):
                    result = {"status": "error", "errors": "invalid or unpermitted tool request"}
                elif tool_dispatch is None:
                    result = {"status": "error", "errors": "tool dispatcher unavailable"}
                else:
                    result = tool_dispatch(name, tool_input)
                self.last_tool_results.append({"name": name, "input": tool_input, "result": result})
                observations.append({"type": "tool_result", "tool_use_id": tool_id, "content": json.dumps(result, ensure_ascii=False)})
            history.append({"role": "user", "content": observations})
            if stage_action is not None:
                stage_action["_usage"] = dict(self.usage)
                return stage_action
        raise RuntimeError(f"tool-use exchange exceeded {self.max_tool_rounds} rounds at {stage}")

