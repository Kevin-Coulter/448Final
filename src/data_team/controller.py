"""Shared offline controller used by baseline and team workflows."""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark.evaluator import score_response
from .data import sha256_file
from .scripted import ScriptedModelAdapter
from .tools import TOOL_DOCUMENTATION, ResourceLimits, ToolResult, inspect_dataset


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class RunRecorder:
    root: Path
    condition: str
    question_id: str
    question_text: str
    data_sha256: str
    limits: ResourceLimits
    model_id: str = "scripted-offline"
    run_kind: str = "scripted"
    configuration_revision: str = "current-working-tree"
    preflight: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.run_id = f"{self.condition}-{self.question_id}-{uuid.uuid4().hex[:10]}"
        self.directory = self.root / self.run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.events_path = self.directory / "events.jsonl"
        self.event_number = 0
        self.started_at = _utc_now()
        self.manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "condition": self.condition,
            "question_id": self.question_id,
            "question": self.question_text,
            "data_sha256": self.data_sha256,
            "model": {"id": self.model_id, "settings": {"scripted": self.run_kind == "scripted"}},
            "run_kind": self.run_kind,
            "configuration_revision": self.configuration_revision,
            "preflight": self.preflight,
            "limits": {
                "timeout_seconds": self.limits.timeout_seconds,
                "preflight_timeout_seconds": self.limits.preflight_timeout_seconds,
                "memory_mb": self.limits.memory_mb,
                "output_chars": self.limits.output_chars,
                "max_python_calls": self.limits.max_python_calls,
                "max_correction_cycles": self.limits.max_correction_cycles,
            },
            "api_usage": {"input_tokens": 0, "output_tokens": 0, "estimated_cost_usd": 0.0, "model_calls": 0},
            "status": "running",
            "started_at": self.started_at,
        }
        self._write_manifest()

    def _write_manifest(self) -> None:
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    def event(self, event_type: str, role: str | None = None, payload: Any = None, visible_to: list[str] | None = None) -> None:
        self.event_number += 1
        event = {
            "event_number": self.event_number,
            "timestamp": _utc_now(),
            "event_type": event_type,
            "condition": self.condition,
            "question_id": self.question_id,
            "role": role,
            "visible_to": visible_to or [],
            "payload": payload,
        }
        with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            handle.flush()

    def finish(self, status: str, outcome: dict[str, Any]) -> None:
        self.manifest.update({"status": status, "terminal_state": outcome.get("terminal_state", "failed"), "outcome": outcome, "ended_at": _utc_now()})
        self._write_manifest()

    def record_api_usage(self, usage: dict[str, Any]) -> None:
        self.manifest["api_usage"] = {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "estimated_cost_usd": usage.get("actual_cost_usd", 0.0),
            "model_calls": usage.get("model_calls", 0),
            "stop_reason": usage.get("stop_reason"),
        }
        self._write_manifest()


class SharedController:
    """Orchestrate scripted baseline/team actions through the shared tools."""

    def __init__(self, csv_path: str | Path, public_question: dict[str, Any], public_profile: dict[str, Any], public_dictionary: dict[str, Any], key: dict[str, Any], executor: Any, recorder: RunRecorder, limits: ResourceLimits | None = None) -> None:
        self.csv_path = Path(csv_path)
        self.question = public_question
        self.profile = public_profile
        self.dictionary = public_dictionary
        self.key = key
        self.executor = executor
        self.recorder = recorder
        self.limits = limits or ResourceLimits()
        self.python_calls = 0
        self.correction_cycles = 0
        self.execution_results: list[ToolResult] = []
        self.execution_ids: list[str] = []
        self.execution_metadata: dict[str, dict[str, Any]] = {}
        self.current_stage: str | None = None
        self.role_histories: dict[str, list[dict[str, Any]]] = {"baseline": [], "analyst": [], "programmer": [], "reviewer": []}
        self.recoverable_errors: list[dict[str, Any]] = []
        self.public_context = {
            "question": self.question,
            "profile": self.profile,
            "dictionary": self.dictionary,
            "tool_documentation": TOOL_DOCUMENTATION,
        }
        self.recorder.event("initial_context", payload={"context": self.public_context}, visible_to=["baseline", "analyst", "programmer", "reviewer"])

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "inspect_dataset":
            result = self._inspect("controller-tool", arguments.get("operation", "profile"))
        elif name == "execute_python":
            result = self._execute("controller-tool", arguments.get("code", ""))
        else:
            return {"status": "error", "errors": "unpermitted tool"}
        return result.as_dict()

    def _consume_adapter_result(self, tool: str, code: str | None = None) -> ToolResult | None:
        pending = getattr(self, "_pending_adapter_results", [])
        for index, item in enumerate(pending):
            if item["name"] == tool and (code is None or item["input"].get("code") == code):
                pending.pop(index)
                payload = item["result"]
                return ToolResult(**{key: payload.get(key) for key in ToolResult.__dataclass_fields__ if key in payload})
        return None

    def _ask(self, adapter: ScriptedModelAdapter, role: str, stage: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        self.current_stage = stage
        visible_context = {**self.public_context, **(context or {})}
        visible_context = {**visible_context, "role": role}
        self.role_histories[role].append({"stage": stage, "context": copy.deepcopy(visible_context)})
        # This is deliberately emitted before the model call.  The interactive
        # observer can therefore show the active role while a provider request
        # is still in flight.
        self.recorder.event("stage_started", role=role, payload={"stage": stage}, visible_to=[role, "controller"])
        action = adapter.next(stage, visible_context, self._dispatch_tool)
        self._pending_adapter_results = list(getattr(adapter, "last_tool_results", []))
        if hasattr(adapter, "usage"):
            self.recorder.record_api_usage(adapter.usage)
        self.recorder.event("model_message", role=role, payload={"stage": stage, "action": action, "visible_context": visible_context}, visible_to=[role])
        return action

    def _inspect(self, role: str, operation: str = "profile") -> ToolResult:
        pending = self._consume_adapter_result("inspect_dataset")
        if pending is not None:
            return pending
        self.recorder.event("tool_request", role=role, payload={"tool": "inspect_dataset", "operation": operation}, visible_to=[role])
        result = inspect_dataset(self.csv_path, operation=operation)
        self.recorder.event("tool_observation", role=role, payload=result.as_dict(), visible_to=[role])
        return result

    def _execute(self, role: str, code: str) -> ToolResult:
        pending = self._consume_adapter_result("execute_python", code)
        if pending is not None:
            return pending
        if self.python_calls >= self.limits.max_python_calls:
            result = ToolResult("execute_python", f"limit-{uuid.uuid4().hex}", "limit_exhausted", None, "maximum Python-call limit exhausted", 0, execution_id=f"exec-limit-{uuid.uuid4().hex}")
        else:
            self.python_calls += 1
            self.recorder.event("stage_started", role=role, payload={"stage": self.current_stage, "operation": "execute_python"}, visible_to=[role, "controller"])
            result = self.executor.execute(code)
        self.execution_results.append(result)
        if result.execution_id:
            self.execution_ids.append(result.execution_id)
            self.execution_metadata[result.execution_id] = {"role": role, "stage": self.current_stage}
        self.recorder.event("tool_request", role=role, payload={"tool": "execute_python", "code": code, "stage": self.current_stage, "execution_role": role}, visible_to=[role])
        observation = result.as_dict()
        observation["execution_stage"] = self.current_stage
        observation["execution_role"] = role
        self.recorder.event("tool_observation", role=role, payload=observation, visible_to=[role])
        if result.status in {"error", "timeout", "output_limit"}:
            self._record_recoverable_error(
                "execution",
                {"stage": self.current_stage, "role": role, "execution_id": result.execution_id, "status": result.status, "error": result.errors},
            )
        return result

    def _record_recoverable_error(self, kind: str, payload: dict[str, Any]) -> None:
        record = {"kind": kind, **payload}
        self.recoverable_errors.append(record)
        self.recorder.event("recoverable_error", role="controller", payload=record, visible_to=["controller"])

    @staticmethod
    def _path_present(value: Any, path: str) -> bool:
        if isinstance(value, list):
            return bool(value) and all(SharedController._path_present(item, path) for item in value)
        parts = path.split(".", 1)
        if not parts[0]:
            return True
        if not isinstance(value, dict) or parts[0] not in value:
            return False
        return len(parts) == 1 or SharedController._path_present(value[parts[0]], parts[1])

    @staticmethod
    def _path_value(value: Any, path: str) -> tuple[bool, Any]:
        if isinstance(value, list):
            values = []
            for item in value:
                present, nested = SharedController._path_value(item, path)
                if not present:
                    return False, None
                values.append(nested)
            return bool(value), values
        parts = path.split(".", 1)
        if not parts[0]:
            return True, value
        if not isinstance(value, dict) or parts[0] not in value:
            return False, None
        if len(parts) == 1:
            return True, value[parts[0]]
        return SharedController._path_value(value[parts[0]], parts[1])

    @staticmethod
    def _shape_matches(value: Any, shape: str) -> bool:
        if shape == "object":
            return isinstance(value, dict)
        if shape == "array":
            return isinstance(value, list)
        if shape == "string":
            return isinstance(value, str)
        if shape == "boolean":
            return isinstance(value, bool)
        if shape == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if shape == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        return True

    def _candidate_validation(self, result: ToolResult | None) -> tuple[dict[str, Any] | None, str | None]:
        if result is None:
            return None, "no execution was referenced for submission"
        if result.status != "success":
            return None, f"execution {result.execution_id or '<unknown>'} has status {result.status}: {result.errors or 'no execution output'}"
        output = result.actual_output
        if isinstance(output, dict):
            candidate = output
        elif isinstance(output, str):
            try:
                candidate = json.loads(output)
            except json.JSONDecodeError:
                return None, f"execution {result.execution_id or '<unknown>'} did not emit valid JSON; rerun with print(json.dumps({{'answer': ..., 'evidence': ...}}))"
        else:
            return None, f"execution {result.execution_id or '<unknown>'} did not emit a JSON object"
        if not isinstance(candidate, dict):
            return None, f"execution {result.execution_id or '<unknown>'} emitted JSON that is not an object"
        if not isinstance(candidate.get("answer"), dict):
                return None, f"execution {result.execution_id or '<unknown>'} is missing an answer object; answer must be a JSON object, so put grouped or ranked rows under answer.rows or a named answer field"
        if not isinstance(candidate.get("evidence"), dict):
            return None, f"execution {result.execution_id or '<unknown>'} is missing an evidence object"
        contract = self.question.get("output_contract", {})
        missing_answer = [field for field in contract.get("answer_fields", []) if not self._path_present(candidate["answer"], field)]
        if missing_answer:
            return None, f"execution {result.execution_id or '<unknown>'} answer is missing required fields: {', '.join(missing_answer)}"
        missing_evidence = [field for field in contract.get("evidence_fields", []) if not self._path_present(candidate["evidence"], field)]
        if missing_evidence:
            return None, f"execution {result.execution_id or '<unknown>'} evidence is missing required fields: {', '.join(missing_evidence)}"
        for path, shape in contract.get("field_shapes", {}).items():
            if "." not in path:
                continue
            root, nested_path = path.split(".", 1)
            present, value = self._path_value(candidate.get(root), nested_path)
            if present and not self._shape_matches(value, shape):
                return None, f"execution {result.execution_id or '<unknown>'} field {path} must be a {shape}"
        return candidate, None

    @staticmethod
    def _canonical_public(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: SharedController._canonical_public(value[key]) for key in sorted(value)}
        if isinstance(value, list):
            values = [SharedController._canonical_public(item) for item in value]
            return sorted(values, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
        return value

    def _derive_public_comparison(self, programmer: dict[str, Any], reviewer: dict[str, Any], independent_execution_id: str, candidate_execution_id: str) -> dict[str, Any]:
        answer_matches = self._canonical_public(programmer.get("answer")) == self._canonical_public(reviewer.get("answer"))
        evidence_matches = self._canonical_public(programmer.get("evidence")) == self._canonical_public(reviewer.get("evidence"))
        programmer_assumptions = programmer.get("assumptions")
        reviewer_assumptions = reviewer.get("assumptions")
        assumptions_match = programmer_assumptions == reviewer_assumptions if programmer_assumptions is not None and reviewer_assumptions is not None else True
        return {
            "independent_execution_id": independent_execution_id,
            "candidate_execution_id": candidate_execution_id,
            "answer_matches": answer_matches,
            "evidence_matches": evidence_matches,
            "assumptions_match": assumptions_match,
            "matches": answer_matches and evidence_matches and assumptions_match,
        }

    def _candidate_from_result(self, result: ToolResult | None) -> dict[str, Any] | None:
        return self._candidate_validation(result)[0]

    def _result_for_action(self, action: dict[str, Any], *, first: ToolResult | None, last: ToolResult | None, default: ToolResult | None, allowed_stages: set[str] | None = None) -> ToolResult | None:
        execution_id = action.get("execution_id")
        if execution_id is not None:
            result = next((result for result in self.execution_results if result.execution_id == execution_id), None)
            if result is None or (allowed_stages is not None and self.execution_metadata.get(execution_id, {}).get("stage") not in allowed_stages):
                return None
            return result
        if action.get("from_execution") == "first":
            return first
        if action.get("from_execution") == "last":
            return last
        return default

    def _execution_action_result(self, action: dict[str, Any], *, allowed_stages: set[str]) -> ToolResult | None:
        """Use a successful current-attempt execution named by an execute-stage action.

        A model may call execute_python while completing an execution stage and then
        return that execution ID in the native stage action.  Accept the direct typed
        field, plus the exact compatibility shape seen in the live trace, but only if
        the referenced result is successful and belongs to an allowed stage.
        """
        execution_id = action.get("execution_id")
        if execution_id is None and isinstance(action.get("code"), str):
            try:
                encoded = json.loads(action["code"])
            except json.JSONDecodeError:
                encoded = None
            if isinstance(encoded, dict):
                execution_id = encoded.get("execution_id")
        if not execution_id:
            return None
        result = self._result_for_action(
            {"execution_id": execution_id},
            first=None,
            last=None,
            default=None,
            allowed_stages=allowed_stages,
        )
        return result if result is not None and result.status == "success" else None

    def _execute_stage_action(self, role: str, stage: str, action: dict[str, Any], *, allowed_stages: set[str]) -> ToolResult:
        """Resolve a typed execution action or return a recoverable validation result."""
        execution_id = action.get("execution_id")
        if execution_id is not None:
            result = self._result_for_action(
                {"execution_id": execution_id},
                first=None,
                last=None,
                default=None,
                allowed_stages=allowed_stages,
            )
            if result is not None:
                return result
            error = f"{stage} execution_id {execution_id!r} is unknown, unsuccessful, or ineligible for this stage"
        elif "code" in action:
            if isinstance(action.get("code"), str):
                return self._execute(role, action["code"])
            error = f"{stage} code must be a string"
        else:
            error = f"{stage} action must contain either code or an eligible execution_id"
        self._record_recoverable_error("action_validation", {"stage": stage, "role": role, "error": error, "action_keys": sorted(action.keys())})
        return ToolResult("execute_python", f"validation-{uuid.uuid4().hex}", "error", None, error, 0, execution_id=f"exec-validation-{uuid.uuid4().hex}")

    def _latest_successful_execution(self, stage: str) -> ToolResult | None:
        for result in reversed(self.execution_results):
            if result.status == "success" and self.execution_metadata.get(result.execution_id or "", {}).get("stage") == stage:
                return result
        return None

    def _execution_reference_from_code(self, code: Any, *, allowed_stages: set[str]) -> tuple[bool, ToolResult | None, str | None]:
        if not isinstance(code, str):
            return False, None, None
        try:
            encoded = json.loads(code)
        except json.JSONDecodeError:
            return False, None, None
        if not isinstance(encoded, dict) or "execution_id" not in encoded:
            return False, None, None
        execution_id = encoded.get("execution_id")
        result = self._result_for_action({"execution_id": execution_id}, first=None, last=None, default=None, allowed_stages=allowed_stages)
        if result is None:
            return True, None, f"execution reference {execution_id!r} is unknown or not allowed for this check"
        self.recorder.event("execution_reference_resolved", role="controller", payload={"execution_id": execution_id, "status": result.status, "source_stage": self.execution_metadata.get(execution_id, {}).get("stage")}, visible_to=["controller", "reviewer"])
        return True, result, None

    def _comparison_validation(self, result: ToolResult | None, independent_execution_id: str | None, candidate_execution_id: str | None) -> tuple[dict[str, Any] | None, str | None]:
        if result is None or result.status != "success":
            return None, "reviewer check did not complete successfully"
        if result.actual_output is None or (isinstance(result.actual_output, str) and not result.actual_output.strip()):
            return None, "reviewer check was empty and provides no verification evidence"
        output = result.actual_output
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError:
                return None, "reviewer check must emit JSON containing comparison and both execution IDs"
        if not isinstance(output, dict):
            return None, "reviewer check must emit a JSON object containing comparison and both execution IDs"
        required = ["comparison", "independent_execution_id", "candidate_execution_id", "matches"]
        missing = [field for field in required if field not in output]
        if missing:
            targeted_fields = {str(key) for key in output if key not in {"answer", "evidence"}}
            targeted_check = bool(targeted_fields)
            if targeted_check:
                output = {"targeted_check": True, **output}
                return output, None
            return None, f"reviewer check is missing required comparison fields: {', '.join(missing)}"
        if independent_execution_id and output.get("independent_execution_id") != independent_execution_id:
            return None, "reviewer check cited the wrong independent execution ID"
        if candidate_execution_id and output.get("candidate_execution_id") != candidate_execution_id:
            return None, "reviewer check cited the wrong candidate execution ID"
        if not isinstance(output.get("matches"), bool):
            return None, "reviewer check field matches must be boolean"
        return output, None

    def _record_reference_error(self, role: str, execution_id: Any, error: str) -> ToolResult:
        result = ToolResult("execute_python", f"reference-{uuid.uuid4().hex}", "error", None, error, 0, execution_id=f"exec-reference-error-{uuid.uuid4().hex}")
        self.recorder.event("execution_reference_rejected", role=role, payload={"execution_id": execution_id, "error": error}, visible_to=[role, "controller"])
        return result

    def _submit(self, role: str, label: str, result: ToolResult | None, candidate: dict[str, Any] | None = None, *, submission_method: str = "model_action") -> dict[str, Any]:
        validation_error = None
        if candidate is None:
            candidate, validation_error = self._candidate_validation(result)
        candidate = copy.deepcopy(candidate)
        score = None
        record_note = None
        if candidate is not None and not self.question.get("interactive"):
            # Scoring stays controller-side; this score is never placed in a later model context.
            score = score_response(self.question["id"], candidate, self.key)
        elif candidate is not None and self.question.get("interactive"):
            record_note = "interactive question: no private benchmark reference answer was used"
        else:
            record_note = None
        record = {"label": label, "candidate": candidate, "execution_ids": [result.execution_id] if result and result.execution_id else [], "score": score, "status": "submitted" if candidate is not None else "unsupported", "submission_method": submission_method}
        if record_note:
            record["scoring_note"] = record_note
        if validation_error:
            record["validation_error"] = validation_error
        self.recorder.event("candidate_submitted", role=role, payload=record, visible_to=[role, "controller"])
        return record

    def _retry_submission(self, adapter: ScriptedModelAdapter, role: str, stage: str, first: ToolResult | None, last: ToolResult | None, provisional: dict[str, Any], *, allowed_stages: set[str]) -> tuple[dict[str, Any], ToolResult | None]:
        if provisional.get("candidate") is not None or not provisional.get("validation_error") or self.correction_cycles >= self.limits.max_correction_cycles:
            return provisional, last
        self.correction_cycles += 1
        self.recorder.event("submission_validation_error", role=role, payload={"stage": stage, "execution_ids": provisional.get("execution_ids", []), "error": provisional["validation_error"]}, visible_to=[role, "controller"])
        retry_allowed_stages = set(allowed_stages) | {stage}
        retry_action = self._ask(adapter, role, stage, {"submission_error": provisional["validation_error"], "submission_instruction": "Use execute_python to emit one structured JSON answer/evidence object with json.dumps, then submit its successful execution_id. The top-level answer and evidence values must both be objects; for scalar, grouped, or ranked results use named answer fields or answer.rows, never a bare list as answer."})
        retry_result = self._result_for_action(retry_action, first=first, last=last, default=None, allowed_stages=retry_allowed_stages)
        if retry_result is None and isinstance(retry_action.get("code"), str):
            retry_result = self._execution_action_result(retry_action, allowed_stages=retry_allowed_stages)
            if retry_result is None:
                retry_result = self._execute(role, retry_action["code"])
        retry = self._submit(role, "provisional", retry_result, submission_method="model_action_retry")
        return retry, retry_result

    def recover_structured_candidate(self, role: str, reason: str, *, status: str, allowed_stages: set[str]) -> dict[str, Any] | None:
        """Submit the latest valid current-attempt execution after a model response failure."""
        for result in reversed(self.execution_results):
            if not result.execution_id or self.execution_metadata.get(result.execution_id, {}).get("stage") not in allowed_stages:
                continue
            candidate = self._candidate_from_result(result)
            if candidate is None:
                continue
            provisional = self._submit(role, "provisional", result, candidate, submission_method="controller_recovery")
            final = self._submit(role, "final", result, candidate, submission_method="controller_recovery")
            outcome = {
                "status": status,
                "recovered_from": reason,
                "recovered_execution_id": result.execution_id,
                "provisional": provisional,
                "final": final,
                "execution_ids": list(self.execution_ids),
            }
            self.recorder.event("candidate_recovered", role="controller", payload={"reason": reason, "execution_id": result.execution_id}, visible_to=["controller"])
            self.recorder.finish(status, outcome)
            return outcome
        return None

    def run_baseline(self, adapter: ScriptedModelAdapter) -> dict[str, Any]:
        self._ask(adapter, "baseline", "baseline.inspect")
        self._inspect("baseline")
        execute_action = self._ask(adapter, "baseline", "baseline.execute")
        # A baseline agent may have produced its own candidate while inspecting.  It
        # remains current-attempt data and is accepted only after candidate validation.
        first_execution = self._execute_stage_action(
            "baseline",
            "baseline.execute",
            execute_action,
            allowed_stages={"baseline.inspect", "baseline.execute"},
        )
        provisional_action = self._ask(adapter, "baseline", "baseline.submit_provisional")
        provisional_result = self._result_for_action(provisional_action, first=first_execution, last=first_execution, default=None, allowed_stages={"baseline.inspect", "baseline.execute", "baseline.self_check"})
        provisional = self._submit("baseline", "provisional", provisional_result)
        provisional, provisional_result = self._retry_submission(adapter, "baseline", "baseline.submit_provisional", first_execution, first_execution, provisional, allowed_stages={"baseline.inspect", "baseline.execute", "baseline.self_check", "baseline.submit_provisional"})
        if provisional.get("candidate") is None:
            outcome = {"status": "submission_error", "terminal_state": "failed", "provisional": provisional, "final": None, "execution_ids": list(self.execution_ids), "recoverable_errors": list(self.recoverable_errors)}
            self.recorder.finish("submission_error", outcome)
            return outcome
        check_action = self._ask(adapter, "baseline", "baseline.self_check")
        check_execution = self._execute_stage_action("baseline", "baseline.self_check", check_action, allowed_stages={"baseline.self_check"})
        final_action = self._ask(adapter, "baseline", "baseline.submit_final")
        final_result = self._result_for_action(final_action, first=first_execution, last=check_execution, default=check_execution, allowed_stages={"baseline.inspect", "baseline.execute", "baseline.self_check", "baseline.submit_provisional"})
        final_candidate = None if "execution_id" in final_action or "from_execution" in final_action else provisional.get("candidate")
        final = self._submit("baseline", "final", final_result, final_candidate)
        finalized = final.get("candidate") is not None and final.get("score") is not None
        status = "complete" if finalized else "execution_error"
        terminal_state = "complete" if finalized else "failed"
        outcome = {"status": status, "terminal_state": terminal_state, "provisional": provisional, "final": final, "execution_ids": list(self.execution_ids), "recoverable_errors": list(self.recoverable_errors)}
        self.recorder.finish(status, outcome)
        return outcome

    def _run_team_v2(self, adapter: ScriptedModelAdapter) -> dict[str, Any]:
        """Run the revised team workflow with an executed independent candidate.

        The reviewer comparison is a controller-visible comparison of two saved,
        public candidates.  It therefore does not spend a worker call merely to
        restate values that are already available, while the reviewer still owns
        the comparison explanation and decision.
        """
        plan_action = self._ask(adapter, "analyst", "team.analyst_plan")
        self.recorder.event("handoff", role="analyst", payload={"to": "programmer", "plan": plan_action.get("plan")}, visible_to=["programmer", "controller"])
        programmer_action = self._ask(adapter, "programmer", "team.programmer_execute", {**self.public_context, "analyst_plan": plan_action.get("plan"), "output_instruction": "Print exactly one compact JSON object with answer and evidence; answer and evidence must both be objects. For grouped or ranked results, put rows under answer.rows or a named answer field, never a bare list as answer. Do not print prose or one row per input record."})
        programmer_execution = self._execute_stage_action("programmer", "team.programmer_execute", programmer_action, allowed_stages={"team.programmer_execute"})
        provisional_action = self._ask(adapter, "programmer", "team.programmer_submit_provisional")
        provisional_result = self._result_for_action(provisional_action, first=programmer_execution, last=programmer_execution, default=None, allowed_stages={"team.programmer_execute", "team.correction"})
        provisional = self._submit("programmer", "provisional", provisional_result)
        provisional, provisional_result = self._retry_submission(adapter, "programmer", "team.programmer_submit_provisional", programmer_execution, programmer_execution, provisional, allowed_stages={"team.programmer_execute", "team.correction"})
        if provisional.get("candidate") is None:
            outcome = {"status": "submission_error", "terminal_state": "failed", "verdict": None, "review_status": "not_started", "provisional": provisional, "final": None, "execution_ids": list(self.execution_ids), "reviewer_pre_disclosure_stages": [], "recoverable_errors": list(self.recoverable_errors)}
            self.recorder.finish("submission_error", outcome)
            return outcome

        def finish_without_review(reason: str, reviewer_candidate: dict[str, Any] | None = None, independent_execution_id: str | None = None) -> dict[str, Any]:
            self.recorder.event("review_incomplete", role="controller", payload={"reason": reason, "independent_execution_id": independent_execution_id}, visible_to=["controller"])
            final = self._submit("controller", "final", provisional_result, provisional.get("candidate"), submission_method="submitted_without_review")
            fallback_complete = final.get("candidate") is not None and (self.question.get("interactive") or final.get("score") is not None)
            outcome = {"status": "submitted_without_review", "terminal_state": "complete" if fallback_complete else "failed", "verdict": None, "review_status": "incomplete", "reviewer_candidate": reviewer_candidate, "independent_execution_id": independent_execution_id, "provisional": provisional, "final": final, "execution_ids": list(self.execution_ids), "reviewer_pre_disclosure_stages": [item["stage"] for item in self.role_histories["reviewer"]], "recoverable_errors": list(self.recoverable_errors), "review_failure": reason}
            self.recorder.finish(outcome["status"], outcome)
            return outcome

        try:
            reviewer_pre_action = self._ask(adapter, "reviewer", "team.reviewer_before_disclosure", {"reviewer_directive": "Before seeing any analyst or programmer work, choose the question's key analytical decision, execute an independent calculation, and state the assumptions and result in independent_check. The execution must print one compact public answer/evidence JSON object."})
            independent_execution = self._latest_successful_execution("team.reviewer_before_disclosure")
            if independent_execution is None and ("code" in reviewer_pre_action or "execution_id" in reviewer_pre_action):
                independent_execution = self._execute_stage_action("reviewer", "team.reviewer_before_disclosure", reviewer_pre_action, allowed_stages={"team.reviewer_before_disclosure"})
            independent_execution_id = independent_execution.execution_id if independent_execution else None
            reviewer_candidate, independent_error = self._candidate_validation(independent_execution)
            self.recorder.event("reviewer_independent_check_committed", role="reviewer", payload={"check": reviewer_pre_action.get("independent_check"), "execution_id": independent_execution_id, "candidate": reviewer_candidate, "validation_error": independent_error, "history_stages": [item["stage"] for item in self.role_histories["reviewer"]]}, visible_to=["reviewer", "controller"])
            if reviewer_candidate is None or independent_execution_id is None:
                return finish_without_review(independent_error or "reviewer did not commit a successful independent candidate", None, independent_execution_id)

            self.recorder.event("disclosure", role="controller", payload={"disclosed_to": "reviewer", "items": ["analyst_plan", "programmer_code", "programmer_output", "provisional_candidate"]}, visible_to=["reviewer"])
            self.role_histories["reviewer"].append({"stage": "team.disclosure", "context": {"analyst_plan": plan_action.get("plan"), "programmer_code": programmer_action.get("code"), "programmer_output": programmer_execution.as_dict(), "provisional_candidate": provisional.get("candidate")}})
            derived_comparison = self._derive_public_comparison(provisional["candidate"], reviewer_candidate, independent_execution_id, provisional_result.execution_id or "")
            self.recorder.event("public_candidate_comparison", role="controller", payload=derived_comparison, visible_to=["reviewer", "controller"])
            comparison_action = self._ask(adapter, "reviewer", "team.reviewer_compare", {"programmer_candidate": provisional["candidate"], "reviewer_candidate": reviewer_candidate, "programmer_execution_id": provisional_result.execution_id, "reviewer_execution_id": independent_execution_id, "derived_public_comparison": derived_comparison, "comparison_instruction": "Compare the saved answer, evidence, units, grouping, and assumptions directly. Do not run Python. If they disagree, explain the exact discrepancy and identify which candidate is supported by the cited execution."})
            comparison_error = None
            if comparison_action.get("independent_execution_id") != independent_execution_id or comparison_action.get("candidate_execution_id") != provisional_result.execution_id:
                comparison_error = "reviewer comparison cited the wrong execution ID"
            elif not isinstance(comparison_action.get("matches"), bool):
                comparison_error = "reviewer comparison matches must be boolean"
            elif not isinstance(comparison_action.get("explanation"), str) or not comparison_action.get("explanation", "").strip():
                comparison_error = "reviewer comparison needs a non-empty explanation"
            elif not comparison_action.get("matches") and comparison_action.get("correct_candidate") not in {"programmer", "reviewer", "unclear"}:
                comparison_error = "disagreement must identify programmer, reviewer, or unclear candidate"
            if comparison_error:
                return finish_without_review(comparison_error, reviewer_candidate, independent_execution_id)
            comparison = {**derived_comparison, "reviewer_matches": comparison_action["matches"], "reviewer_explanation": comparison_action["explanation"], "correct_candidate": comparison_action.get("correct_candidate"), "reviewer_comparison_consistent": comparison_action["matches"] == derived_comparison["matches"]}
            self.recorder.event("reviewer_comparison_validated", role="reviewer", payload=comparison, visible_to=["reviewer", "controller"])
            verdict_action = self._ask(adapter, "reviewer", "team.reviewer_verdict", {"programmer_candidate": provisional["candidate"], "reviewer_candidate": reviewer_candidate, "comparison": comparison, "instruction": "Approve the programmer candidate when the evidence supports it, or request one specific bounded correction when the reviewer candidate is supported. If the programmer is right despite disagreement, approve and explain why."})
            verdict = verdict_action.get("decision")
            final = provisional
            corrected_candidate = None
            if verdict == "request_correction" and self.correction_cycles < self.limits.max_correction_cycles:
                self.correction_cycles += 1
                issue_type = verdict_action.get("issue_type", "implementation")
                route_role = "analyst" if issue_type == "definition" else "programmer"
                issue = verdict_action.get("issue") or comparison.get("reviewer_explanation")
                self.recorder.event("correction_routed", role="controller", payload={"issue_type": issue_type, "to": route_role, "issue": issue}, visible_to=[route_role, "controller"])
                correction_action = self._ask(adapter, route_role, "team.correction", {"issue": issue, "prior_execution_id": programmer_execution.execution_id, "instruction": "Produce one compact JSON answer/evidence object and no prose."})
                corrected_execution = self._execution_action_result(correction_action, allowed_stages={"team.correction"})
                if corrected_execution is None:
                    corrected_execution = self._execute_stage_action(route_role, "team.correction", correction_action, allowed_stages={"team.correction"})
                final_submit_action = self._ask(adapter, route_role, "team.submit_corrected")
                final_result = self._result_for_action(final_submit_action, first=corrected_execution, last=corrected_execution, default=corrected_execution, allowed_stages={"team.programmer_execute", "team.correction"})
                final = self._submit(route_role, "final", final_result)
                corrected_candidate = final.get("candidate")
                if corrected_candidate is not None:
                    corrected_comparison = self._derive_public_comparison(corrected_candidate, reviewer_candidate, independent_execution_id, final_result.execution_id if final_result else "")
                    self.recorder.event("final_public_candidate_comparison", role="controller", payload=corrected_comparison, visible_to=["reviewer", "controller"])
                    final_verdict_action = self._ask(adapter, "reviewer", "team.reviewer_final_verdict", {"corrected_candidate": corrected_candidate, "reviewer_candidate": reviewer_candidate, "comparison": corrected_comparison, "instruction": "Approve the corrected candidate only if it matches the independent executed result and satisfies the public contract."})
                    verdict = final_verdict_action.get("decision", verdict)
            elif verdict == "request_correction":
                verdict = "unresolved"

            if final is provisional:
                final = self._submit("controller", "final", provisional_result, provisional.get("candidate"), submission_method="review_approved")
            finalized = final.get("candidate") is not None and (self.question.get("interactive") or final.get("score") is not None) and verdict in {"approve", "unresolved"}
            status = "approved" if verdict == "approve" else "unresolved"
            outcome = {"status": status, "terminal_state": "complete" if finalized else "failed", "verdict": verdict, "review_status": "completed", "reviewer_candidate": reviewer_candidate, "independent_execution_id": independent_execution_id, "comparison": comparison, "provisional": provisional, "final": final, "execution_ids": list(self.execution_ids), "reviewer_pre_disclosure_stages": [item["stage"] for item in self.role_histories["reviewer"] if item["stage"] != "team.disclosure"], "recoverable_errors": list(self.recoverable_errors)}
            self.recorder.finish(status, outcome)
            return outcome
        except Exception as exc:
            self._record_recoverable_error("review", {"stage": self.current_stage, "role": "reviewer", "error": f"{type(exc).__name__}: {exc}"})
            return finish_without_review(f"{type(exc).__name__}: {exc}", None, None)

    def run_team(self, adapter: ScriptedModelAdapter) -> dict[str, Any]:
        if self.question.get("workflow_revision") == "v2":
            return self._run_team_v2(adapter)

        plan_action = self._ask(adapter, "analyst", "team.analyst_plan")
        self.recorder.event("handoff", role="analyst", payload={"to": "programmer", "plan": plan_action.get("plan")}, visible_to=["programmer", "controller"])
        programmer_action = self._ask(adapter, "programmer", "team.programmer_execute", {**self.public_context, "analyst_plan": plan_action.get("plan")})
        programmer_execution = self._execute_stage_action("programmer", "team.programmer_execute", programmer_action, allowed_stages={"team.programmer_execute"})
        provisional_action = self._ask(adapter, "programmer", "team.programmer_submit_provisional")
        provisional_result = self._result_for_action(provisional_action, first=programmer_execution, last=programmer_execution, default=None, allowed_stages={"team.programmer_execute", "team.correction"})
        provisional = self._submit("programmer", "provisional", provisional_result)
        provisional, provisional_result = self._retry_submission(adapter, "programmer", "team.programmer_submit_provisional", programmer_execution, programmer_execution, provisional, allowed_stages={"team.programmer_execute", "team.correction"})
        if provisional.get("candidate") is None:
            outcome = {"status": "submission_error", "terminal_state": "failed", "verdict": None, "provisional": provisional, "final": None, "execution_ids": list(self.execution_ids), "reviewer_pre_disclosure_stages": [], "recoverable_errors": list(self.recoverable_errors)}
            self.recorder.finish("submission_error", outcome)
            return outcome

        reviewer_pre_action = self._ask(adapter, "reviewer", "team.reviewer_before_disclosure")
        independent_execution = self._latest_successful_execution("team.reviewer_before_disclosure")
        independent_execution_id = independent_execution.execution_id if independent_execution else None
        self.recorder.event("reviewer_independent_check_committed", role="reviewer", payload={"check": reviewer_pre_action.get("independent_check"), "execution_id": independent_execution_id, "history_stages": [item["stage"] for item in self.role_histories["reviewer"]]}, visible_to=["reviewer", "controller"])
        self.recorder.event("disclosure", role="controller", payload={"disclosed_to": "reviewer", "items": ["analyst_plan", "programmer_code", "programmer_output", "provisional_candidate"]}, visible_to=["reviewer"])
        self.role_histories["reviewer"].append({"stage": "team.disclosure", "context": {"analyst_plan": plan_action.get("plan"), "programmer_code": programmer_action.get("code"), "programmer_output": programmer_execution.as_dict(), "provisional_candidate": provisional.get("candidate")}})

        review_context = {**self.public_context, "analyst_plan": plan_action.get("plan"), "programmer_output": programmer_execution.as_dict(), "provisional_candidate": provisional.get("candidate"), "independent_check": reviewer_pre_action.get("independent_check"), "independent_check_execution_id": independent_execution_id, "candidate_execution_id": provisional_result.execution_id if provisional_result else None, "review_comparison_contract": {"required_fields": ["comparison", "independent_execution_id", "candidate_execution_id", "matches"], "instruction": "Print JSON that compares the independent result with the submitted candidate and cites both execution IDs. A referenced execution must be non-empty and itself contain the comparison."}}
        reviewer_check_action = self._ask(adapter, "reviewer", "team.reviewer_execute", review_context)
        referenced, reviewer_execution, reference_error = self._execution_reference_from_code(reviewer_check_action.get("code"), allowed_stages={"team.programmer_execute", "team.reviewer_before_disclosure", "team.reviewer_execute"})
        if referenced:
            reviewer_execution = reviewer_execution or self._record_reference_error("reviewer", reviewer_check_action.get("code"), reference_error or "execution reference could not be resolved")
        else:
            reviewer_execution = self._execute("reviewer", reviewer_check_action["code"])
        reviewer_comparison, review_error = self._comparison_validation(reviewer_execution, independent_execution_id, provisional_result.execution_id if provisional_result else None)
        if review_error and self.correction_cycles < self.limits.max_correction_cycles:
            self.correction_cycles += 1
            self.recorder.event("review_validation_error", role="reviewer", payload={"error": review_error, "independent_execution_id": independent_execution_id, "candidate_execution_id": provisional_result.execution_id if provisional_result else None}, visible_to=["reviewer", "controller"])
            retry_context = {**review_context, "review_validation_error": review_error, "review_retry_instruction": "Run a targeted non-empty check or print the existing independent comparison as JSON; do not execute an execution-ID object as Python."}
            reviewer_check_action = self._ask(adapter, "reviewer", "team.reviewer_execute", retry_context)
            referenced, reviewer_execution, reference_error = self._execution_reference_from_code(reviewer_check_action.get("code"), allowed_stages={"team.programmer_execute", "team.reviewer_before_disclosure", "team.reviewer_execute"})
            if referenced:
                reviewer_execution = reviewer_execution or self._record_reference_error("reviewer", reviewer_check_action.get("code"), reference_error or "execution reference could not be resolved")
            else:
                reviewer_execution = self._execute("reviewer", reviewer_check_action["code"])
            reviewer_comparison, review_error = self._comparison_validation(reviewer_execution, independent_execution_id, provisional_result.execution_id if provisional_result else None)
        if review_error:
            self.recorder.event("review_validation_failed", role="controller", payload={"error": review_error}, visible_to=["controller", "reviewer"])
            final = provisional
            verdict = "unresolved"
            verdict_action = {"decision": "unresolved"}
        else:
            self.recorder.event("reviewer_comparison_validated", role="reviewer", payload={"execution_id": reviewer_execution.execution_id if reviewer_execution else None, "independent_execution_id": independent_execution_id, "candidate_execution_id": provisional_result.execution_id if provisional_result else None, "matches": reviewer_comparison.get("matches")}, visible_to=["reviewer", "controller"])
            verdict_action = self._ask(adapter, "reviewer", "team.reviewer_verdict", {"reviewer_output": reviewer_execution.as_dict(), "review_comparison": reviewer_comparison})
            verdict = verdict_action.get("decision")
        final = provisional
        if verdict == "request_correction" and self.correction_cycles < self.limits.max_correction_cycles:
            self.correction_cycles += 1
            issue_type = verdict_action.get("issue_type", "implementation")
            route_role = "analyst" if issue_type == "definition" else "programmer"
            self.recorder.event("correction_routed", role="controller", payload={"issue_type": issue_type, "to": route_role, "issue": verdict_action.get("issue")}, visible_to=[route_role, "controller"])
            correction_action = self._ask(adapter, route_role, "team.correction", {"issue": verdict_action.get("issue"), "prior_execution_id": programmer_execution.execution_id})
            corrected_execution = self._execution_action_result(correction_action, allowed_stages={"team.correction"})
            if corrected_execution is None:
                corrected_execution = self._execute_stage_action(route_role, "team.correction", correction_action, allowed_stages={"team.correction"})
            final_submit_action = self._ask(adapter, route_role, "team.submit_corrected")
            final_result = self._result_for_action(final_submit_action, first=corrected_execution, last=corrected_execution, default=None, allowed_stages={"team.programmer_execute", "team.correction"})
            final = self._submit(route_role, "final", final_result)
            if final.get("candidate") is not None:
                final_review_action = self._ask(adapter, "reviewer", "team.reviewer_final_check", {"corrected_candidate": final.get("candidate"), "corrected_output": corrected_execution.as_dict()})
                final_review_execution = self._execute("reviewer", final_review_action["code"])
                final_verdict_action = self._ask(adapter, "reviewer", "team.reviewer_final_verdict", {"reviewer_output": final_review_execution.as_dict()})
                verdict = final_verdict_action.get("decision", verdict)
        elif verdict == "request_correction":
            verdict = "unresolved"

        if final is provisional:
            # Preserve a distinct final record even when review approves without a correction.
            final = self._submit("controller", "final", programmer_execution, provisional.get("candidate"))

        finalized = final.get("candidate") is not None and (self.question.get("interactive") or final.get("score") is not None) and verdict in {"approve", "unresolved"}
        if verdict == "approve":
            status = "approved"
        else:
            status = "unresolved"
        outcome = {"status": status, "terminal_state": "complete" if finalized else "failed", "verdict": verdict, "provisional": provisional, "final": final, "execution_ids": list(self.execution_ids), "reviewer_pre_disclosure_stages": [item["stage"] for item in self.role_histories["reviewer"] if item["stage"] != "team.disclosure"], "recoverable_errors": list(self.recoverable_errors)}
        self.recorder.finish(status, outcome)
        return outcome


def build_recorder(root: str | Path, condition: str, question: dict[str, Any], csv_path: str | Path, limits: ResourceLimits, *, model_id: str = "scripted-offline", run_kind: str = "scripted", configuration_revision: str = "current-working-tree", preflight: dict[str, Any] | None = None) -> RunRecorder:
    return RunRecorder(Path(root), condition, question["id"], question["prompt"], sha256_file(csv_path), limits, model_id=model_id, run_kind=run_kind, configuration_revision=configuration_revision, preflight=preflight)

