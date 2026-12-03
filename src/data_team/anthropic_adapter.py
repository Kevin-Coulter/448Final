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


DEFAULT_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_PRICING = {"input_usd_per_million": 1.0, "output_usd_per_million": 5.0}
PILOT_ALLOCATION_USD = 7.83
DEMO_RESERVE_USD = 2.00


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

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.pricing["input_usd_per_million"] / 1_000_000 + output_tokens * self.pricing["output_usd_per_million"] / 1_000_000

    def reserve(self, amount: float) -> str:
        if self.state["actual_cost_usd"] + self.state["reserved_usd"] + amount > self.ceiling_usd + 1e-12:
            raise BudgetExhausted(f"budget exhausted before request; needed ${amount:.6f}")
        token = uuid.uuid4().hex
        self.state["reserved_usd"] += amount
        self.state["attempts"].append({"reservation_id": token, "reserved_usd": amount, "status": "reserved"})
        self._save()
        return token

    def settle(self, reservation_id: str, *, input_tokens: int, output_tokens: int, model_calls: int, stop_reason: str, interrupted: bool = False) -> dict[str, Any]:
        attempt = next(item for item in self.state["attempts"] if item["reservation_id"] == reservation_id)
        actual = self.estimate(input_tokens, output_tokens)
        if interrupted:
            actual = max(actual, float(attempt["reserved_usd"]))
        self.state["reserved_usd"] -= attempt["reserved_usd"]
        self.state["actual_cost_usd"] += actual
        attempt.update({"input_tokens": input_tokens, "output_tokens": output_tokens, "model_calls": model_calls, "actual_usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}, "estimated_usd": actual, "stop_reason": stop_reason, "status": "interrupted" if interrupted else "settled"})
        self._save()
        return attempt


class BudgetExhausted(RuntimeError):
    pass


class ModelResponseError(RuntimeError):
    """A model response could not be converted into the requested action."""

    def __init__(self, message: str, *, status: str, stop_reason: str | None, usage: dict[str, Any]) -> None:
        super().__init__(message)
        self.status = status
        self.stop_reason = stop_reason
        self.usage = dict(usage)


def anthropic_tools() -> list[dict[str, Any]]:
    return [
        {"name": "inspect_dataset", "description": "Inspect the public flights dataset.", "input_schema": {"type": "object", "properties": {"operation": {"type": "string", "enum": ["profile", "column_summary", "sample"]}, "columns": {"type": "array", "items": {"type": "string"}}, "sample_rows": {"type": "integer"}}, "required": ["operation"]}},
        {"name": "execute_python", "description": "Execute model-written pandas code in the restricted worker. The code must print the candidate or evidence.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}},
    ]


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
        prompt = {"stage": stage, "context": public_context, "instruction": "Choose the next permitted action. Write analysis code yourself when using execute_python. Return one JSON action matching this stage."}
        history.append({"role": "user", "content": json.dumps(prompt, ensure_ascii=False)})
        self.last_tool_results = []
        for _ in range(self.max_tool_rounds):
            payload = {"model": self.model_id, "max_tokens": self.max_output_tokens, "system": "You are a data-science role in a controlled experiment. Use only public context and permitted tools. Never request or infer private scores.", "messages": history, "tools": anthropic_tools()}
            input_estimate = max(1, len(json.dumps(payload)) // 4)
            reservation = self.ledger.reserve(self.ledger.estimate(input_estimate, self.max_output_tokens)) if self.ledger else None
            try:
                response = self.transport.create(payload, self.api_key)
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
                except json.JSONDecodeError as exc:
                    status = "truncated_response" if stop_reason == "max_tokens" else "invalid_json_response"
                    raise ModelResponseError(
                        f"model did not return a JSON action for {stage}: {exc}",
                        status=status,
                        stop_reason=stop_reason,
                        usage=self.usage,
                    ) from exc
                action["stage"] = action.get("stage", stage)
                action["_usage"] = dict(self.usage)
                return action
            if tool_dispatch is None:
                raise RuntimeError("model requested a tool but no controller dispatcher was provided")
            observations = []
            for block in tool_blocks:
                name, tool_input, tool_id = block.get("name"), block.get("input", {}), block.get("id")
                if name not in {tool["name"] for tool in anthropic_tools()} or not isinstance(tool_input, dict):
                    result = {"status": "error", "errors": "invalid or unpermitted tool request"}
                else:
                    result = tool_dispatch(name, tool_input)
                self.last_tool_results.append({"name": name, "input": tool_input, "result": result})
                observations.append({"type": "tool_result", "tool_use_id": tool_id, "content": json.dumps(result, ensure_ascii=False)})
            history.append({"role": "user", "content": observations})
        raise RuntimeError(f"tool-use exchange exceeded {self.max_tool_rounds} rounds at {stage}")

