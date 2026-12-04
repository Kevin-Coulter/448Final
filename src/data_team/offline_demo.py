"""Scripted baseline/team demonstrations and controller-only regressions."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from benchmark.evaluator import load_key
from .controller import SharedController, build_recorder
from .data import sha256_file
from .scripted import PILOT_P01_CHECK_CODE, PILOT_P01_CODE, PILOT_P02_CHECK_CODE, PILOT_P02_CODE, ScriptedModelAdapter, json_candidate_output
from .tools import DEFAULT_WORKER_IMAGE, DeterministicToolExecutor, IsolatedPythonExecutor, ResourceLimits, ToolResult


def _load_public(repo_root: Path, question_id: str, questions_path: Path | None = None) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    questions = json.loads((questions_path or (repo_root / "benchmark" / "questions.json")).read_text(encoding="utf-8"))
    question = next(item for group in ("pilots", "scored") for item in questions[group] if item["id"] == question_id)
    profile = json.loads((repo_root / "data" / "manifest.json").read_text(encoding="utf-8"))
    dictionary = json.loads((repo_root / "data" / "dictionary.json").read_text(encoding="utf-8"))
    return question, profile, dictionary


def baseline_actions(question_id: str = "P01") -> list[dict[str, Any]]:
    code = PILOT_P02_CODE if question_id == "P02" else PILOT_P01_CODE
    check_code = PILOT_P02_CHECK_CODE if question_id == "P02" else PILOT_P01_CHECK_CODE
    return [
        {"stage": "baseline.inspect", "role": "baseline", "operation": "profile"},
        {"stage": "baseline.execute", "role": "baseline", "code": code},
        {"stage": "baseline.submit_provisional", "role": "baseline", "from_execution": "last"},
        {"stage": "baseline.self_check", "role": "baseline", "code": check_code},
        {"stage": "baseline.submit_final", "role": "baseline", "from_execution": "first"},
    ]


def team_approval_actions(question_id: str = "P01") -> list[dict[str, Any]]:
    code = PILOT_P02_CODE if question_id == "P02" else PILOT_P01_CODE
    check_code = PILOT_P02_CHECK_CODE if question_id == "P02" else PILOT_P01_CHECK_CODE
    return [
        {"stage": "team.analyst_plan", "role": "analyst", "plan": "Count distinct non-missing destinations and return the count with identifiers."},
        {"stage": "team.programmer_execute", "role": "programmer", "code": code},
        {"stage": "team.programmer_submit_provisional", "role": "programmer", "from_execution": "last"},
        {"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "Recompute distinct destination count from a fresh dataframe."},
        {"stage": "team.reviewer_execute", "role": "reviewer", "code": check_code},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"},
    ]


def _fixture_key() -> dict[str, Any]:
    return {
        "scored": {
            "Q07": {
                "id": "Q07",
                "answer": {"rate_by_origin": {"EWR": 50.0}},
                "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 50.0}]},
                "precision": {"rate_by_origin": 2, "percentage": 2},
            }
        },
        "pilots": {},
    }


def _fixture_correction_actions() -> list[dict[str, Any]]:
    return [
        {"stage": "team.analyst_plan", "role": "analyst", "plan": "Use observed arrival delays as the denominator; include arr_delay exactly 15."},
        {"stage": "team.programmer_execute", "role": "programmer", "code": "# scripted fixture code: first attempt"},
        {"stage": "team.programmer_submit_provisional", "role": "programmer", "from_execution": "last"},
        {"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "Count observed delays separately; expected denominator is 2 because one delay is unknown."},
        {"stage": "team.reviewer_execute", "role": "reviewer", "code": "# scripted fixture verification"},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "request_correction", "issue_type": "implementation", "issue": "The provisional denominator includes the unknown arrival delay."},
        {"stage": "team.correction", "role": "programmer", "code": "# scripted fixture corrected code"},
        {"stage": "team.submit_corrected", "role": "programmer", "from_execution": "last"},
        {"stage": "team.reviewer_final_check", "role": "reviewer", "code": "# scripted fixture final verification"},
        {"stage": "team.reviewer_final_verdict", "role": "reviewer", "decision": "approve"},
    ]


def run_fixture_correction(root: Path, csv_path: Path, question: dict[str, Any], profile: dict[str, Any], dictionary: dict[str, Any], limits: ResourceLimits) -> dict[str, Any]:
    wrong = {"answer": {"rate_by_origin": {"EWR": 33.33}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 3, "percentage": 33.33}]}}
    check = {"eligible_count": 2, "exact_15_included": True, "unknown_excluded": True, "on_time_present": True}
    corrected = {"answer": {"rate_by_origin": {"EWR": 50.0}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 50.0}]}}
    executor = DeterministicToolExecutor([
        {"actual_output": json_candidate_output(wrong)},
        {"actual_output": json.dumps(check)},
        {"actual_output": json_candidate_output(corrected)},
        {"actual_output": json.dumps({"verified_observed_count": 2})},
    ])
    recorder = build_recorder(root, "team-fixture-correction", question, csv_path, limits)
    recorder.event("fixture_definition", payload={"rows": [{"arr_delay": 15, "meaning": "exactly-15-minute delay"}, {"arr_delay": None, "meaning": "unknown delay"}, {"arr_delay": 0, "meaning": "on-time arrival"}], "executor": "deterministic-test-stub", "isolation_verified": False}, visible_to=["controller"])
    controller = SharedController(csv_path, question, profile, dictionary, _fixture_key(), executor, recorder, limits)
    outcome = controller.run_team(ScriptedModelAdapter(_fixture_correction_actions()))
    provisional = outcome["provisional"]
    final = outcome["final"]
    assert provisional["candidate"] != final["candidate"], "fixture correction did not change the candidate"
    assert provisional["candidate"]["evidence"]["rows"][0]["observed_count"] == 3
    assert final["candidate"]["evidence"]["rows"][0]["observed_count"] == 2
    assert final["score"]["fully_correct"] is True
    assert final["execution_ids"] != provisional["execution_ids"]
    events = [json.loads(line) for line in (recorder.directory / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    commit_index = next(i for i, event in enumerate(events) if event["event_type"] == "reviewer_independent_check_committed")
    disclosure_index = next(i for i, event in enumerate(events) if event["event_type"] == "disclosure")
    assert commit_index < disclosure_index
    reviewer_pre_message = next(event for event in events if event["event_type"] == "model_message" and event["role"] == "reviewer" and event["payload"]["stage"] == "team.reviewer_before_disclosure")
    reviewer_pre_text = json.dumps(reviewer_pre_message["payload"]["visible_context"])
    assert "provisional_candidate" not in reviewer_pre_text
    assert "analyst_plan" not in reviewer_pre_text
    return {"run_id": recorder.run_id, "outcome": outcome, "reviewer_check_before_disclosure": True, "fixture_execution_unverified": True}


def run_controller_regressions(root: Path, csv_path: Path, question: dict[str, Any], profile: dict[str, Any], dictionary: dict[str, Any], limits: ResourceLimits) -> dict[str, Any]:
    key = _fixture_key()
    correct = {"actual_output": json_candidate_output({"answer": {"rate_by_origin": {"EWR": 50.0}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 50.0}]}})}
    check = {"actual_output": json.dumps({"verified_observed_count": 2})}

    approval_recorder = build_recorder(root, "team-regression-approval", question, csv_path, limits)
    approval_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([correct, check]), approval_recorder, limits)
    approval = approval_controller.run_team(ScriptedModelAdapter(_fixture_correction_actions()[:5] + [{"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"}]))
    # The shortened approval script stops before a correction and should approve after the reviewer verdict.
    assert approval["status"] == "approved", approval

    unresolved_actions = _fixture_correction_actions()[:-1] + [{"stage": "team.reviewer_final_verdict", "role": "reviewer", "decision": "unresolved"}]
    unresolved_recorder = build_recorder(root, "team-regression-unresolved", question, csv_path, limits)
    unresolved_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([correct, check, correct, check]), unresolved_recorder, limits)
    unresolved = unresolved_controller.run_team(ScriptedModelAdapter(unresolved_actions))
    assert unresolved["status"] == "unresolved", unresolved

    error_limits = ResourceLimits(max_correction_cycles=0)
    error_recorder = build_recorder(root, "baseline-regression-python-error", question, csv_path, error_limits)
    error_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([{"status": "error", "errors": "synthetic Python error"}, {"status": "error", "errors": "synthetic Python error"}]), error_recorder, error_limits)
    error_outcome = error_controller.run_baseline(ScriptedModelAdapter([{"stage": "baseline.inspect", "role": "baseline"}, {"stage": "baseline.execute", "role": "baseline", "code": "raise RuntimeError('synthetic')"}, {"stage": "baseline.submit_provisional", "role": "baseline", "from_execution": "last"}, {"stage": "baseline.self_check", "role": "baseline", "code": "raise RuntimeError('synthetic')"}, {"stage": "baseline.submit_final", "role": "baseline", "from_execution": "first"}]))
    assert error_outcome["status"] == "submission_error", error_outcome
    assert error_outcome["terminal_state"] == "failed" and error_outcome["recoverable_errors"], error_outcome

    exhausted_limits = ResourceLimits(max_python_calls=0, max_correction_cycles=0)
    exhausted_recorder = build_recorder(root, "baseline-regression-exhausted", question, csv_path, exhausted_limits)
    exhausted_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([]), exhausted_recorder, exhausted_limits)
    exhausted = exhausted_controller.run_baseline(ScriptedModelAdapter(baseline_actions()))
    assert exhausted["status"] == "submission_error" and exhausted["terminal_state"] == "failed", exhausted

    structured_recorder = build_recorder(root, "baseline-regression-execution-id", question, csv_path, limits)
    structured_executor = DeterministicToolExecutor([
        {"execution_id": "exec-check", "actual_output": json.dumps({"verified": True})},
    ])
    structured_controller = SharedController(csv_path, question, profile, dictionary, key, structured_executor, structured_recorder, limits)
    historical_execution_id = "exec-aa675af0270e4eb8b48f6c49ac38bfbf"
    structured_result = ToolResult("execute_python", "request-structured", "success", correct["actual_output"], None, 0, execution_id=historical_execution_id)
    structured_controller.execution_results.append(structured_result)
    structured_controller.execution_ids.append(historical_execution_id)
    structured_controller.execution_metadata[historical_execution_id] = {"role": "controller-tool", "stage": "baseline.inspect"}
    structured = structured_controller.run_baseline(ScriptedModelAdapter([
        {"stage": "baseline.inspect", "role": "baseline"},
        {"stage": "baseline.execute", "role": "baseline", "execution_id": historical_execution_id},
        {"stage": "baseline.submit_provisional", "role": "baseline", "execution_id": historical_execution_id},
        {"stage": "baseline.self_check", "role": "baseline", "code": "# structured check"},
        {"stage": "baseline.submit_final", "role": "baseline", "execution_id": historical_execution_id},
    ]))
    assert structured["final"]["score"]["fully_correct"] is True, structured
    assert structured["final"]["execution_ids"] == [historical_execution_id], structured

    wrong_recorder = build_recorder(root, "baseline-regression-valid-wrong", question, csv_path, limits)
    wrong_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([]), wrong_recorder, limits)
    wrong_result = ToolResult("execute_python", "request-valid-wrong", "success", json_candidate_output({
        "answer": {"rate_by_origin": {"EWR": 49.0}},
        "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 49.0}]},
    }), None, 0, execution_id="exec-valid-wrong")
    wrong_submission = wrong_controller._submit("baseline", "final", wrong_result)
    assert wrong_submission["status"] == "submitted", wrong_submission
    assert wrong_submission["score"]["answer_correct"] is False, wrong_submission
    assert wrong_submission["score"]["evidence_correct"] is False, wrong_submission
    assert wrong_submission["score"]["fully_correct"] is False, wrong_submission

    retry_recorder = build_recorder(root, "baseline-regression-submit-retry-stage", question, csv_path, limits)
    retry_executor = DeterministicToolExecutor([{"execution_id": "exec-retry-check", "actual_output": json.dumps({"verified": True})}])
    retry_controller = SharedController(csv_path, question, profile, dictionary, key, retry_executor, retry_recorder, limits)
    repr_execution_id = "exec-baseline-repr"
    corrected_execution_id = "exec-baseline-submit-retry"
    retry_controller.execution_results.extend([
        ToolResult("execute_python", "request-repr", "success", repr({"answer": {"rate_by_origin": {"EWR": 50.0}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 50.0}]}}), None, 0, execution_id=repr_execution_id),
        ToolResult("execute_python", "request-retry", "success", correct["actual_output"], None, 0, execution_id=corrected_execution_id),
    ])
    retry_controller.execution_ids.extend([repr_execution_id, corrected_execution_id])
    retry_controller.execution_metadata[repr_execution_id] = {"role": "controller-tool", "stage": "baseline.inspect"}
    retry_controller.execution_metadata[corrected_execution_id] = {"role": "controller-tool", "stage": "baseline.submit_provisional"}
    retried = retry_controller.run_baseline(ScriptedModelAdapter([
        {"stage": "baseline.inspect", "role": "baseline"},
        {"stage": "baseline.execute", "role": "baseline", "execution_id": repr_execution_id},
        {"stage": "baseline.submit_provisional", "role": "baseline", "execution_id": repr_execution_id},
        {"stage": "baseline.submit_provisional", "role": "baseline", "execution_id": corrected_execution_id},
        {"stage": "baseline.self_check", "role": "baseline", "code": "# retry check"},
        {"stage": "baseline.submit_final", "role": "baseline", "execution_id": corrected_execution_id},
    ]))
    assert retried["status"] == "complete" and retried["final"]["score"]["fully_correct"] is True, retried

    recovery_recorder = build_recorder(root, "baseline-regression-recovery", question, csv_path, limits)
    recovery_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([{"execution_id": "exec-recover", "actual_output": correct["actual_output"]}]), recovery_recorder, limits)
    recovery_controller.current_stage = "baseline.inspect"
    recovery_controller._execute("controller-tool", "# candidate already ran")
    recovered = recovery_controller.recover_structured_candidate("baseline", "invalid_json_response", status="controller_recovered", allowed_stages={"baseline.inspect", "baseline.execute", "baseline.self_check"})
    assert recovered is not None and recovered["final"]["score"]["fully_correct"] is True, recovered
    assert recovered["recovered_execution_id"] == "exec-recover", recovered

    team_recorder = build_recorder(root, "team-regression-stage-completion", question, csv_path, limits)
    team_executor = DeterministicToolExecutor([
        {"execution_id": "exec-programmer", "actual_output": correct["actual_output"]},
        {"execution_id": "exec-reviewer", "actual_output": json.dumps({"verified": True, "distinct_count": 50.0})},
    ])
    team_controller = SharedController(csv_path, question, profile, dictionary, key, team_executor, team_recorder, limits)
    team_stage = team_controller.run_team(ScriptedModelAdapter([
        {"stage": "team.analyst_plan", "role": "analyst", "plan": {"goal": "compute the fixture rate", "steps": ["use observed delays"], "output_format": "answer and evidence"}},
        {"stage": "team.programmer_execute", "role": "programmer", "code": "# programmer candidate"},
        {"stage": "team.programmer_submit_provisional", "role": "programmer", "execution_id": "exec-programmer"},
        {"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "Recompute the rate from a fresh execution."},
        {"stage": "team.reviewer_execute", "role": "reviewer", "code": "# reviewer verification"},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"},
    ]))
    team_events = [json.loads(line) for line in team_recorder.events_path.read_text(encoding="utf-8").splitlines()]
    team_event_types = [event["event_type"] for event in team_events]
    assert team_stage["status"] == "approved", team_stage
    assert team_stage["final"]["execution_ids"] == ["exec-programmer"], team_stage
    assert all(event_type in team_event_types for event_type in ("handoff", "reviewer_independent_check_committed", "disclosure", "candidate_submitted")), team_event_types

    compatibility_recorder = build_recorder(root, "team-regression-execution-id-action", question, csv_path, limits)
    compatibility_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([]), compatibility_recorder, limits)
    compatibility_result = ToolResult("execute_python", "request-compat", "success", correct["actual_output"], None, 0, execution_id="exec-compat")
    compatibility_controller.execution_results.append(compatibility_result)
    compatibility_controller.execution_metadata["exec-compat"] = {"role": "controller-tool", "stage": "team.programmer_execute"}
    reused = compatibility_controller._execution_action_result({"code": json.dumps({"execution_id": "exec-compat"})}, allowed_stages={"team.programmer_execute"})
    assert reused is compatibility_result, "the observed execution-id action shape was not reused"

    analyst_recorder = build_recorder(root, "team-regression-analyst-candidate", question, csv_path, limits)
    analyst_controller = SharedController(csv_path, question, profile, dictionary, key, DeterministicToolExecutor([{"execution_id": "exec-analyst", "actual_output": correct["actual_output"]}]), analyst_recorder, limits)
    analyst_controller.current_stage = "team.analyst_plan"
    analyst_controller._execute("controller-tool", "# invalid analyst candidate")
    assert analyst_controller.recover_structured_candidate("programmer", "invalid_json_response", status="controller_recovered", allowed_stages={"team.programmer_execute", "team.correction"}) is None
    return {"direct_approval": approval["status"], "unresolved_after_revision_limit": unresolved["status"], "python_error": error_outcome["status"], "exhausted_limit": exhausted["status"], "execution_id_submission": structured["final"]["score"]["fully_correct"], "baseline_submit_retry_stage": retried["final"]["score"]["fully_correct"], "valid_wrong_submission": {"submitted": wrong_submission["status"] == "submitted", "answer_correct": wrong_submission["score"]["answer_correct"], "evidence_correct": wrong_submission["score"]["evidence_correct"], "fully_correct": wrong_submission["score"]["fully_correct"]}, "candidate_recovery": recovered["final"]["score"]["fully_correct"], "team_stage_completion": team_stage["status"], "execution_id_action_reused": True, "analyst_candidate_blocked": True}


def run_v2_controller_regressions(root: Path, csv_path: Path, question: dict[str, Any], profile: dict[str, Any], dictionary: dict[str, Any], limits: ResourceLimits) -> dict[str, Any]:
    """Exercise V2 comparison, correction, reviewer failure, and worker errors offline."""
    v2_question = copy.deepcopy(question)
    v2_question["workflow_revision"] = "v2"
    v2_question.setdefault("output_contract", {})["field_shapes"] = {"answer.rate_by_origin": "object", "evidence.rows": "array"}
    key = _fixture_key()
    correct = {"answer": {"rate_by_origin": {"EWR": 50.0}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 2, "percentage": 50.0}]}}
    wrong = {"answer": {"rate_by_origin": {"EWR": 33.33}}, "evidence": {"rows": [{"origin": "EWR", "late_count": 1, "observed_count": 3, "percentage": 33.33}]}}

    def run(name: str, results: list[dict[str, Any]], actions: list[dict[str, Any]]) -> tuple[dict[str, Any], RunRecorder]:
        recorder = build_recorder(root, name, v2_question, csv_path, limits)
        controller = SharedController(csv_path, v2_question, profile, dictionary, key, DeterministicToolExecutor(results), recorder, limits)
        return controller.run_team(ScriptedModelAdapter(actions)), recorder

    prefix = [
        {"stage": "team.analyst_plan", "role": "analyst", "plan": {"goal": "compute the public rate", "steps": ["filter observed delays", "count late", "divide"], "output_format": "compact answer and evidence JSON"}},
        {"stage": "team.programmer_execute", "role": "programmer", "code": "# compact programmer calculation"},
        {"stage": "team.programmer_submit_provisional", "role": "programmer", "from_execution": "last"},
        {"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "Independently compute numerator, denominator, rate, and the exclusion assumption.", "code": "# independent compact calculation"},
    ]
    agreement, agreement_recorder = run("team-v2-regression-agreement", [
        {"execution_id": "exec-programmer", "actual_output": json_candidate_output(correct)},
        {"execution_id": "exec-reviewer", "actual_output": json_candidate_output(correct)},
    ], prefix + [
        {"stage": "team.reviewer_compare", "role": "reviewer", "independent_execution_id": "exec-reviewer", "candidate_execution_id": "exec-programmer", "matches": True, "explanation": "Both saved candidates have the same requested rate and evidence."},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"},
    ])
    assert agreement["status"] == "approved" and agreement["review_status"] == "completed", agreement

    correction, correction_recorder = run("team-v2-regression-review-corrects", [
        {"execution_id": "exec-programmer", "actual_output": json_candidate_output(wrong)},
        {"execution_id": "exec-reviewer", "actual_output": json_candidate_output(correct)},
        {"execution_id": "exec-corrected", "actual_output": json_candidate_output(correct)},
    ], prefix + [
        {"stage": "team.reviewer_compare", "role": "reviewer", "independent_execution_id": "exec-reviewer", "candidate_execution_id": "exec-programmer", "matches": False, "correct_candidate": "reviewer", "explanation": "The programmer used denominator 3; the independent execution excludes the unknown delay and uses denominator 2."},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "request_correction", "issue_type": "implementation", "issue": "Use the observed-delay denominator from the independent execution."},
        {"stage": "team.correction", "role": "programmer", "code": "# corrected compact calculation"},
        {"stage": "team.submit_corrected", "role": "programmer", "from_execution": "last"},
        {"stage": "team.reviewer_final_verdict", "role": "reviewer", "decision": "approve"},
    ])
    assert correction["provisional"]["score"]["fully_correct"] is False and correction["final"]["score"]["fully_correct"] is True, correction

    reviewer_wrong, reviewer_wrong_recorder = run("team-v2-regression-review-wrong", [
        {"execution_id": "exec-programmer", "actual_output": json_candidate_output(correct)},
        {"execution_id": "exec-reviewer", "actual_output": json_candidate_output(wrong)},
    ], prefix + [
        {"stage": "team.reviewer_compare", "role": "reviewer", "independent_execution_id": "exec-reviewer", "candidate_execution_id": "exec-programmer", "matches": False, "correct_candidate": "programmer", "explanation": "The programmer's executed denominator and rate are supported; the independent check is the discrepant candidate."},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"},
    ])
    assert reviewer_wrong["final"]["score"]["fully_correct"] is True and reviewer_wrong["verdict"] == "approve", reviewer_wrong

    incomplete, incomplete_recorder = run("team-v2-regression-review-incomplete", [
        {"execution_id": "exec-programmer", "actual_output": json_candidate_output(correct)},
    ], prefix[:3] + [{"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "I could not complete the independent calculation."}])
    assert incomplete["status"] == "submitted_without_review" and incomplete["review_status"] == "incomplete" and incomplete["final"]["score"]["fully_correct"] is True, incomplete

    recovered, recovered_recorder = run("team-v2-regression-output-recovery", [
        {"status": "output_limit", "errors": "stdout or stderr exceeded the configured output limit", "execution_id": "exec-too-large"},
        {"execution_id": "exec-compact", "actual_output": json_candidate_output(correct)},
        {"execution_id": "exec-reviewer", "actual_output": json_candidate_output(correct)},
    ], prefix[:3] + [
        {"stage": "team.programmer_submit_provisional", "role": "programmer", "code": "# compact retry"},
        {"stage": "team.reviewer_before_disclosure", "role": "reviewer", "independent_check": "Independently compute numerator, denominator, and rate.", "code": "# independent compact calculation"},
        {"stage": "team.reviewer_compare", "role": "reviewer", "independent_execution_id": "exec-reviewer", "candidate_execution_id": "exec-compact", "matches": True, "explanation": "The compact retry and independent candidate agree."},
        {"stage": "team.reviewer_verdict", "role": "reviewer", "decision": "approve"},
    ])
    assert recovered["status"] == "approved" and recovered["final"]["score"]["fully_correct"] is True, recovered

    def reviewer_contexts(recorder: RunRecorder) -> list[dict[str, Any]]:
        return [json.loads(line)["payload"]["visible_context"] for line in recorder.events_path.read_text(encoding="utf-8").splitlines() if json.loads(line)["event_type"] == "model_message" and json.loads(line)["payload"]["stage"] == "team.reviewer_before_disclosure"]
    pre_context = reviewer_contexts(agreement_recorder)[0]
    assert "analyst_plan" not in pre_context and "provisional_candidate" not in pre_context
    return {
        "independent_agreement": agreement["status"] == "approved",
        "reviewer_corrected_wrong_programmer": correction["provisional"]["score"]["fully_correct"] is False and correction["final"]["score"]["fully_correct"] is True,
        "incorrect_reviewer_did_not_overturn_programmer": reviewer_wrong["final"]["score"]["fully_correct"] is True,
        "valid_candidate_preserved_without_review": incomplete["status"] == "submitted_without_review",
        "output_limit_recovered": recovered["status"] == "approved",
        "reviewer_independence_preserved": True,
        "run_ids": [agreement_recorder.run_id, correction_recorder.run_id, reviewer_wrong_recorder.run_id, incomplete_recorder.run_id, recovered_recorder.run_id],
    }


def _real_worker_smoke_checks(executor: IsolatedPythonExecutor) -> dict[str, Any]:
    first = executor.execute("df['__fresh_worker_marker'] = 1\nprint({'marker_added': '__fresh_worker_marker' in df.columns})")
    second = executor.execute("print({'marker_present_on_new_execution': '__fresh_worker_marker' in df.columns})")
    readonly = executor.execute("df.to_csv('/workspace/data/flights.csv', index=False)\nprint('write unexpectedly succeeded')")
    bounded = executor.execute("print('x' * 20000)")
    timeout = executor.execute("while True:\n    pass")
    cleanup_probe = executor.execute("print({'cleanup_probe': True})")
    return {
        "fresh_dataframe": {"first": first.as_dict(), "second": second.as_dict(), "passed": first.status == "success" and second.status == "success" and "False" in str(second.actual_output)},
        "read_only_csv_mount": {"result": readonly.as_dict(), "passed": readonly.status == "error"},
        "bounded_output": {"result": bounded.as_dict(), "passed": bounded.status == "output_limit"},
        "timeout_cleanup": {"timeout": timeout.as_dict(), "cleanup_probe": cleanup_probe.as_dict(), "passed": timeout.status == "timeout" and cleanup_probe.status == "success"},
        "settings_inspected": executor.isolation_settings,
    }


def run_actual_demos(repo_root: Path, output_root: Path, question_id: str = "P02", required_worker_checks: bool = False) -> dict[str, Any]:
    csv_path = repo_root / "flights.csv"
    question, profile, dictionary = _load_public(repo_root, question_id)
    key = load_key(repo_root / "benchmark" / "private" / "reference_answer_key.json")
    limits = ResourceLimits()
    executor = IsolatedPythonExecutor(csv_path, limits)
    baseline_recorder = build_recorder(output_root, "baseline", question, csv_path, limits)
    baseline = SharedController(csv_path, question, profile, dictionary, key, executor, baseline_recorder, limits).run_baseline(ScriptedModelAdapter(baseline_actions(question_id)))
    team_recorder = build_recorder(output_root, "team", question, csv_path, limits)
    team = SharedController(csv_path, question, profile, dictionary, key, executor, team_recorder, limits).run_team(ScriptedModelAdapter(team_approval_actions(question_id)))
    smoke = _real_worker_smoke_checks(executor) if required_worker_checks and executor.backend["available"] else None
    return {"isolation": executor.backend, "worker_image": DEFAULT_WORKER_IMAGE, "baseline": baseline, "team": team, "question_id": question_id, "worker_smoke_checks": smoke}


def run_offline_demo(repo_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    repo = Path(repo_root)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    question, profile, dictionary = _load_public(repo, "Q07")
    limits = ResourceLimits()
    fixture = run_fixture_correction(output, repo / "flights.csv", question, profile, dictionary, limits)
    regressions = run_controller_regressions(output, repo / "flights.csv", question, profile, dictionary, limits)
    v2_regressions = run_v2_controller_regressions(output, repo / "flights.csv", question, profile, dictionary, limits)
    actual = run_actual_demos(repo, output, "P01")
    return {"status": "passed", "data_sha256": sha256_file(repo / "flights.csv"), "fixture_correction": fixture, "controller_regressions": regressions, "v2_controller_regressions": v2_regressions, "actual_csv_demos": actual, "api_calls": 0, "api_cost_usd": 0.0}


def run_required_real_worker_verification(repo_root: str | Path, output_root: str | Path) -> tuple[int, dict[str, Any]]:
    repo = Path(repo_root)
    result = run_actual_demos(repo, Path(output_root), "P02", required_worker_checks=True)
    if not result["isolation"]["available"]:
        return 2, {"status": "blocked", "reason": result["isolation"]["reason"], "isolation": result["isolation"], "worker_image": result["worker_image"], "baseline": result["baseline"], "team": result["team"]}
    baseline = result["baseline"]
    team = result["team"]
    smoke = result["worker_smoke_checks"]
    passed = baseline["status"] == "complete" and team["status"] == "approved" and baseline["final"]["score"]["fully_correct"] and team["final"]["score"]["fully_correct"] and all(check["passed"] for check in (smoke["fresh_dataframe"], smoke["read_only_csv_mount"], smoke["bounded_output"], smoke["timeout_cleanup"]))
    return (0 if passed else 3), {"status": "passed" if passed else "failed", **result}

