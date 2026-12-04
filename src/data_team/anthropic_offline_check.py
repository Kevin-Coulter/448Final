"""Offline contract checks for the real Anthropic adapter code."""

from __future__ import annotations

import json
import copy
import io
import os
import subprocess
import tempfile
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

from .anthropic_adapter import AnthropicModelAdapter, BudgetExhausted, ModelResponseError, STAGE_ACTION_TOOL_NAMES, SpendingLedger, _validate_stage_action
from .tools import detect_isolation_backend, resolve_container_executable


class FakeTransport:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses, self.requests = list(responses), []

    def create(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        self.requests.append(copy.deepcopy(payload))
        return self.responses.pop(0)


class RejectedTransport:
    def create(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        raise urllib.error.HTTPError("https://api.anthropic.invalid/v1/messages", 401, "Unauthorized", {}, None)


class Rejected400Transport:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def create(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        self.requests.append(copy.deepcopy(payload))
        body = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "synthetic invalid tool schema"}}).encode("utf-8")
        raise urllib.error.HTTPError("https://api.anthropic.invalid/v1/messages", 400, "Bad Request", {"request-id": "req-offline-400"}, io.BytesIO(body))


def _text(action: dict[str, Any]) -> dict[str, Any]:
    return {"stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 8}, "content": [{"type": "text", "text": json.dumps(action)}]}


def run_offline_adapter_checks() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cmpsc448-anthropic-check-") as directory:
        ledger = SpendingLedger(Path(directory) / "spending.json")
        transport = FakeTransport([
            {"stop_reason": "tool_use", "usage": {"input_tokens": 12, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "toolu_1", "name": "execute_python", "input": {"code": "print({'ok': True})"}}]},
            _text({"stage": "baseline.execute", "code": "print({'ok': True})"}),
        ])
        observed: list[tuple[str, dict[str, Any]]] = []
        adapter = AnthropicModelAdapter(transport=transport, ledger=ledger)
        action = adapter.next("baseline.execute", {"role": "baseline", "question": "public"}, lambda name, args: (observed.append((name, args)) or {"status": "success", "actual_output": "ok"}))
        assert action["code"] == "print({'ok': True})"
        assert observed == [("execute_python", {"code": "print({'ok': True})"})]
        tool_result_message = transport.requests[1]["messages"][-1]["content"][0]
        assert tool_result_message["tool_use_id"] == "toolu_1" and tool_result_message["type"] == "tool_result"
        success = {"tool_call_candidate": True, "matching_tool_use_id": True}

        error_transport = FakeTransport([
            {"stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "toolu_error", "name": "execute_python", "input": {"code": "bad"}}]},
            _text({"stage": "baseline.execute", "code": "retry"}),
        ])
        error_adapter = AnthropicModelAdapter(transport=error_transport)
        error_adapter.next("baseline.execute", {"role": "baseline", "question": "public"}, lambda _name, _args: {"status": "error", "errors": "synthetic tool failure"})
        error_observation = error_transport.requests[1]["messages"][-1]["content"][0]["content"]
        assert "synthetic tool failure" in error_observation
        tool_error = {"tool_error_returned": True}

        truncated_transport = FakeTransport([
            {"stop_reason": "tool_use", "usage": {"input_tokens": 14, "output_tokens": 6}, "content": [{"type": "tool_use", "id": "toolu_truncated", "name": "execute_python", "input": {"code": "print(1)"}}]},
            {"stop_reason": "max_tokens", "usage": {"input_tokens": 18, "output_tokens": 1200}, "content": [{"type": "text", "text": "{\"stage\":\"baseline.submit_provisional"}]},
            {"stop_reason": "max_tokens", "usage": {"input_tokens": 20, "output_tokens": 1200}, "content": [{"type": "text", "text": "{\"stage\":\"baseline.submit_provisional"}]},
        ])
        truncated_observed: list[tuple[str, dict[str, Any]]] = []
        truncated_adapter = AnthropicModelAdapter(transport=truncated_transport)
        try:
            truncated_adapter.next(
                "baseline.submit_provisional",
                {"role": "baseline", "question": "public"},
                lambda name, args: (truncated_observed.append((name, args)) or {"status": "success", "actual_output": "prior output"}),
            )
        except ModelResponseError as exc:
            assert exc.status == "truncated_response"
            assert exc.stop_reason == "max_tokens"
        else:
            raise AssertionError("truncated model response did not produce a clear status")
        assert truncated_observed == [("execute_python", {"code": "print(1)"})]
        assert truncated_transport.requests[1]["messages"][-1]["content"][0]["type"] == "tool_result"
        truncation = {"status": "truncated_response", "prior_tool_output_preserved": True}

        handoff_transport = FakeTransport([
            {"stop_reason": "tool_use", "usage": {"input_tokens": 20, "output_tokens": 8}, "content": [{"type": "tool_use", "id": "toolu_plan_python", "name": "execute_python", "input": {"code": "print(json.dumps({'rows': 3}))"}}]},
            {"stop_reason": "end_turn", "usage": {"input_tokens": 24, "output_tokens": 12}, "content": [{"type": "text", "text": "The calculation is complete; the plan is to hand it to the programmer."}]},
            {"stop_reason": "tool_use", "usage": {"input_tokens": 28, "output_tokens": 18}, "content": [{"type": "tool_use", "id": "toolu_plan", "name": STAGE_ACTION_TOOL_NAMES["team.analyst_plan"], "input": {"plan": {"goal": "summarize the result", "steps": ["use the successful calculation"], "output_format": "answer and evidence"}}}]},
        ])
        handoff_adapter = AnthropicModelAdapter(transport=handoff_transport)
        handoff_action = handoff_adapter.next("team.analyst_plan", {"role": "analyst", "question": "public"}, lambda _name, _args: {"status": "success", "actual_output": "{\"rows\":3}"})
        assert handoff_action["plan"]["goal"] == "summarize the result"
        assert handoff_transport.requests[1]["tool_choice"] == {"type": "auto"}
        assert handoff_transport.requests[2]["tool_choice"] == {"type": "tool", "name": STAGE_ACTION_TOOL_NAMES["team.analyst_plan"]}
        assert {tool["name"] for tool in handoff_transport.requests[2]["tools"]} >= {"inspect_dataset", "execute_python", STAGE_ACTION_TOOL_NAMES["team.analyst_plan"]}
        handoff = {"python_then_prose_then_native_plan": True, "completion_tool_required": True, "plan_parsed_directly": True}

        native_stage_transport = FakeTransport([
            {"stop_reason": "tool_use", "usage": {"input_tokens": 20, "output_tokens": 8}, "content": [{"type": "tool_use", "id": "toolu_stage", "name": STAGE_ACTION_TOOL_NAMES["team.programmer_execute"], "input": {"execution_id": "exec-programmer"}}]},
            _text({"stage": "team.programmer_submit_provisional", "execution_id": "exec-programmer"}),
        ])
        native_stage_adapter = AnthropicModelAdapter(transport=native_stage_transport)
        first_stage = native_stage_adapter.next("team.programmer_execute", {"role": "programmer", "question": "public"})
        assert first_stage["execution_id"] == "exec-programmer"
        native_stage_adapter.next("team.programmer_submit_provisional", {"role": "programmer", "question": "public"})
        continued_messages = native_stage_transport.requests[1]["messages"]
        assert continued_messages[2]["content"][0]["type"] == "tool_result"
        assert continued_messages[2]["content"][0]["tool_use_id"] == "toolu_stage"
        native_stage_continuation = {"native_stage_tool_result_inserted": True, "tool_use_id_preserved": True}

        malformed_transport = FakeTransport([
            {"stop_reason": "end_turn", "usage": {"input_tokens": 15, "output_tokens": 7}, "content": [{"type": "text", "text": "prose"}]},
            {"stop_reason": "end_turn", "usage": {"input_tokens": 17, "output_tokens": 9}, "content": [{"type": "text", "text": "still prose"}]},
        ])
        malformed_adapter = AnthropicModelAdapter(transport=malformed_transport, max_tool_rounds=3)
        try:
            malformed_adapter.next("team.analyst_plan", {"role": "analyst", "question": "public"})
        except ModelResponseError as exc:
            assert exc.status == "invalid_json_response"
        else:
            raise AssertionError("repeated malformed stage output did not terminate")
        assert len(malformed_transport.requests) == 2
        malformed = {"status": "invalid_json_response", "bounded_requests": 2}

        exhausted_transport = FakeTransport([_text({"stage": "x"})])
        exhausted_ledger = SpendingLedger(Path(directory) / "exhausted.json", allocation_usd=0.000001)
        exhausted_adapter = AnthropicModelAdapter(transport=exhausted_transport, ledger=exhausted_ledger)
        try:
            exhausted_adapter.next("x", {"role": "baseline", "question": "public"})
        except BudgetExhausted:
            pass
        else:
            raise AssertionError("budget exhaustion did not stop before transport")
        assert exhausted_transport.requests == []
        budget = {"transport_requests": 0}

        balance_ledger = SpendingLedger(Path(directory) / "balance.json")
        balance_ledger.state["actual_cost_usd"] = 0.179752
        balance_ledger._save()
        expected_balance = 7.650248
        assert abs(balance_ledger.spendable_experiment_balance_usd - expected_balance) < 1e-12
        assert abs(balance_ledger.display_state()["spendable_experiment_balance_usd"] - expected_balance) < 1e-12
        displayed_balance = balance_ledger.display_state()["spendable_experiment_balance_usd"]
        balance_reservation = balance_ledger.reserve(expected_balance)
        assert balance_ledger.state["reserved_usd"] == expected_balance
        balance = {
            "displayed_balance_usd": displayed_balance,
            "pre_request_guard_accepts_full_balance": True,
            "demo_reserve_usd": balance_ledger.state["demo_reserve_usd"],
            "reservation_id": balance_reservation,
        }

        rejected_ledger = SpendingLedger(Path(directory) / "rejected.json")
        rejected_adapter = AnthropicModelAdapter(transport=RejectedTransport(), ledger=rejected_ledger)
        try:
            rejected_adapter.next("baseline.inspect", {"role": "baseline", "question": "public"})
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        else:
            raise AssertionError("HTTP 401 was not propagated")
        assert rejected_ledger.state["actual_cost_usd"] == 0.0
        assert rejected_ledger.state["reserved_usd"] == 0.0
        rejected_attempt = rejected_ledger.state["attempts"][-1]
        assert rejected_attempt["status"] == "rejected"
        assert rejected_attempt["provider_reported_usage"] == {"input_tokens": 0, "output_tokens": 0, "model_calls": 0}
        authentication_rejection = {"status": "rejected", "provider_usage": 0, "charged_usd": 0.0, "open_reservations": 0}

        rejected400_ledger = SpendingLedger(Path(directory) / "rejected-400.json")
        rejected400_transport = Rejected400Transport()
        rejected400_adapter = AnthropicModelAdapter(transport=rejected400_transport, ledger=rejected400_ledger)
        try:
            rejected400_adapter.next("team.programmer_execute", {"role": "programmer", "question": "public", "analyst_plan": {"goal": "count destinations"}})
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
        else:
            raise AssertionError("synthetic HTTP 400 was not propagated")
        diagnostic = rejected400_adapter.last_provider_error
        assert diagnostic is not None
        assert diagnostic["provider_request_id"] == "req-offline-400"
        assert diagnostic["provider_error_type"] == "invalid_request_error"
        assert diagnostic["provider_error_message"] == "synthetic invalid tool schema"
        request = diagnostic["request"]
        assert request["stage"] == "team.programmer_execute"
        assert request["tool_choice"] == {"type": "auto"}
        assert [tool["name"] for tool in request["tools"]] == ["inspect_dataset", "execute_python", STAGE_ACTION_TOOL_NAMES["team.programmer_execute"]]
        assert request["tools"][-1]["input_schema"]["has_anyOf"] is False
        assert request["tools"][-1]["input_schema"]["property_types"] == {"code": "string", "execution_id": "string"}
        assert [message["role"] for message in request["messages"]] == ["user"]
        assert all(block.get("id") is None and block.get("tool_use_id") is None for message in request["messages"] for block in message["content"])
        try:
            _validate_stage_action("team.programmer_execute", {"stage": "team.programmer_execute"})
        except ModelResponseError as exc:
            assert exc.status == "invalid_stage_action"
        else:
            raise AssertionError("controller did not enforce the required-any programmer action")
        rejected400_attempt = rejected400_ledger.state["attempts"][-1]
        assert rejected400_attempt["status"] == "rejected_conservative"
        assert rejected400_attempt["provider_reported_usage"] is None
        assert rejected400_attempt["conservative_estimate_usd"] == rejected400_attempt["estimated_usd"]
        provider_error_capture = {"sanitized_body_and_request": True, "programmer_request_shape_regression": True, "top_level_anyOf_removed": True, "controller_required_any_preserved": True, "conservative_ledger_label": True}

        disclosure_transport = FakeTransport([_text({"stage": "team.reviewer_before_disclosure", "independent_check": "private reviewer work"}), _text({"stage": "team.reviewer_execute", "code": "print(1)"})])
        disclosure_adapter = AnthropicModelAdapter(transport=disclosure_transport)
        disclosure_adapter.next("team.reviewer_before_disclosure", {"role": "reviewer", "question": "public", "independent_check": "private reviewer work"})
        disclosure_adapter.next("team.reviewer_execute", {"role": "reviewer", "question": "public", "analyst_plan": "public plan", "provisional_candidate": {"answer": "public candidate"}})
        before = json.dumps(disclosure_transport.requests[0]["messages"])
        after = json.dumps(disclosure_transport.requests[1]["messages"])
        assert "analyst_plan" not in before and "provisional_candidate" not in before
        assert "analyst_plan" in after and "provisional_candidate" in after
        disclosure = {"before_private_team_context": True, "after_disclosure_context": True, "private_scoring_absent": all('"score":' not in json.dumps(request) for request in disclosure_transport.requests)}
        assert disclosure["private_scoring_absent"]
        with tempfile.TemporaryDirectory(prefix="cmpsc448-docker-fallback-") as fallback_root:
            fallback_path = Path(fallback_root) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe"
            fallback_path.parent.mkdir(parents=True)
            fallback_path.write_text("offline-test-executable", encoding="utf-8")
            path_executable = Path(fallback_root) / "path-docker.exe"
            path_executable.write_text("path-executable", encoding="utf-8")
            commands: list[list[str]] = []

            def fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
                commands.append(command)
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

            with patch("data_team.tools.os.name", "nt"), patch.dict(os.environ, {"LOCALAPPDATA": fallback_root}, clear=False), patch("data_team.tools.shutil.which", return_value=str(path_executable)):
                path_resolved = resolve_container_executable("docker")
            assert path_resolved == str(path_executable.resolve())

            with patch("data_team.tools.os.name", "nt"), patch.dict(os.environ, {"LOCALAPPDATA": fallback_root}, clear=False), patch("data_team.tools.shutil.which", return_value=None), patch("data_team.tools.subprocess.run", side_effect=fake_run):
                resolved = resolve_container_executable("docker")
                fallback_backend = detect_isolation_backend()
            assert resolved == str(fallback_path.resolve())
            assert fallback_backend["available"] is True
            assert fallback_backend["executable"] == str(fallback_path.resolve())
            assert commands == [[str(fallback_path.resolve()), "info"], [str(fallback_path.resolve()), "image", "inspect", "cmpsc448-worker:offline"]]
        docker_fallback = {"path_fallback": True, "path_precedence_preserved": True, "absolute_path_reused_for_probes": True}
        return {"status": "passed", "tool_call_candidate": success, "tool_error": tool_error, "truncated_response": truncation, "analyst_handoff": handoff, "native_stage_continuation": native_stage_continuation, "malformed_completion": malformed, "budget_exhaustion": budget, "balance_calculation": balance, "authentication_rejection": authentication_rejection, "provider_error_capture": provider_error_capture, "reviewer_disclosure": disclosure, "docker_fallback": docker_fallback, "api_calls": 0, "api_cost_usd": 0.0}

