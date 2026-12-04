"""Command-line entry points for the offline milestone."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import urllib.error
from pathlib import Path
from typing import Any

from .data import load_flights, profile_dataset
from .dictionary import build_dictionary


REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_CONFIGURATION_REVISION = "scored-freeze-v1"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")


def verify_dataset(csv_path: Path, manifest_path: Path, dictionary_path: Path) -> int:
    manifest = profile_dataset(csv_path)
    frame = load_flights(csv_path)
    _write_json(manifest_path, manifest)
    _write_json(dictionary_path, build_dictionary(frame))
    print(json.dumps({"manifest": str(manifest_path), "dictionary": str(dictionary_path), "checks": manifest["checks"]}, indent=2))
    return 0 if all(check["passed"] for check in manifest["checks"].values()) else 1


def generate_key(csv_path: Path, question_path: Path, key_path: Path) -> int:
    from benchmark.reference import generate_reference_key

    key = generate_reference_key(csv_path, question_path)
    _write_json(key_path, key)
    print(json.dumps({"key": str(key_path), "data_sha256": key["data_sha256"], "scored_questions": len(key["scored"])}, indent=2))
    return 0


def run_checks(csv_path: Path, question_path: Path, key_path: Path) -> int:
    from benchmark.checks import run_all_checks

    results = run_all_checks(csv_path, question_path, key_path)
    print(json.dumps(results, indent=2, sort_keys=False))
    return 0


def run_offline_demo(repo_root: Path, output_root: Path) -> int:
    from .offline_demo import run_offline_demo as run_demo

    result = run_demo(repo_root, output_root)
    print(json.dumps(result, indent=2, sort_keys=False))
    return 0


def run_required_real_worker(repo_root: Path, output_root: Path) -> int:
    from .offline_demo import run_required_real_worker_verification

    exit_code, result = run_required_real_worker_verification(repo_root, output_root)
    print(json.dumps(result, indent=2, sort_keys=False))
    return exit_code


def run_anthropic_offline_check() -> int:
    from .anthropic_offline_check import run_offline_adapter_checks
    print(json.dumps(run_offline_adapter_checks(), indent=2))
    return 0


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze_configuration(repo_root: Path, output_path: Path, model_id: str) -> int:
    from .anthropic_adapter import anthropic_tools
    from .tools import ResourceLimits

    questions_path = Path(getattr(freeze_configuration, "questions_path", repo_root / "benchmark" / "questions.json"))
    questions_payload = json.loads(questions_path.read_text(encoding="utf-8"))
    public_questions = [*questions_payload["pilots"], *questions_payload["scored"]]
    limits = ResourceLimits()
    try:
        code_revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--short"], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        code_revision, dirty = "unavailable", None
    snapshot = {
        "configuration_revision": getattr(freeze_configuration, "configuration_revision", FROZEN_CONFIGURATION_REVISION),
        "code_revision": code_revision,
        "working_tree_dirty_at_freeze": dirty,
        "model": {"id": model_id, "max_output_tokens": 1200, "max_tool_rounds": 8, "pricing_usd_per_million": {"input": 1.0, "output": 5.0}},
        "prompts": {
            "system": "You are a data-science role in a controlled experiment. Use only public context and permitted tools. Never request or infer private scores.",
            "stage_user_template": "{stage, context, instruction}; the instruction names the stage action contract and directs reuse of a successful execution_id for complete structured output.",
            "reviewer_independence": "Reviewer before disclosure receives only the original public context and must commit a question-specific independent check and execution before team work is disclosed.",
        },
        "tool_schemas": {"by_stage": {stage: anthropic_tools(stage) for stage in [None, *sorted(__import__("data_team.anthropic_adapter", fromlist=["STAGE_ACTIONS"]).STAGE_ACTIONS)]}},
        "resource_limits": {
            "agent_python_timeout_seconds": limits.timeout_seconds,
            "preflight_timeout_seconds": limits.preflight_timeout_seconds,
            "memory_mb": limits.memory_mb,
            "output_chars": limits.output_chars,
            "max_python_calls": limits.max_python_calls,
            "max_correction_cycles": limits.max_correction_cycles,
        },
        "data": {"path": "flights.csv", "sha256": _file_sha256(repo_root / "flights.csv"), "row_count": 336776},
        "question_set": {"path": questions_path.relative_to(repo_root).as_posix(), "sha256": _file_sha256(questions_path), "ids": [item["id"] for item in public_questions], "scored_ids": [item["id"] for item in questions_payload["scored"]]},
        "scorer": {"evaluator_path": "benchmark/evaluator.py", "evaluator_sha256": _file_sha256(repo_root / "benchmark" / "evaluator.py"), "reference_key_path": "benchmark/private/reference_answer_key.json", "reference_key_sha256": _file_sha256(repo_root / "benchmark" / "private" / "reference_answer_key.json")},
        "run_order": "baseline first for odd-numbered scored questions, team first for even-numbered scored questions; one pair per question; no selective reruns",
        "private_materials_excluded": True,
    }
    _write_json(output_path, snapshot)
    print(json.dumps({"status": "written", "path": str(output_path), "configuration_revision": snapshot["configuration_revision"], "scored_questions": len(questions_payload["scored"])}))
    return 0


def prepare_v2_questions(repo_root: Path, output_path: Path) -> int:
    from .v2_questions import build_v2_questions
    build_v2_questions(repo_root / "benchmark" / "questions.json", output_path)
    print(json.dumps({"status": "written", "path": str(output_path), "question_revision": "v2-frozen-public-questions"}))
    return 0


def run_live_pair(repo_root: Path, output_root: Path, question_id: str, model_id: str, spending_path: Path, *, baseline_only: bool = False, baseline_first: bool = False, questions_path: Path | None = None, key_path: Path | None = None, run_kind: str = "live-pilot", configuration_revision: str = FROZEN_CONFIGURATION_REVISION) -> int:
    from .anthropic_adapter import AnthropicModelAdapter, BudgetExhausted, ModelResponseError, SpendingLedger
    from .controller import SharedController, build_recorder
    from benchmark.evaluator import load_key
    from .offline_demo import _load_public
    from .tools import IsolatedPythonExecutor, ResourceLimits, run_worker_preflight

    question, profile, dictionary = _load_public(repo_root, question_id, questions_path)
    limits = ResourceLimits()
    executor = IsolatedPythonExecutor(repo_root / "flights.csv", limits)
    preflight = run_worker_preflight(
        executor,
        expected_data_sha256=profile["sha256"],
        expected_row_count=profile["row_count"],
    )
    if not preflight["passed"]:
        print(json.dumps({"status": "preflight_failed", "preflight": preflight, "api_calls": 0, "api_cost_usd": 0.0}, indent=2))
        return 2
    ledger = SpendingLedger(spending_path)
    key = load_key(key_path or (repo_root / "benchmark" / "private" / "reference_answer_key.json"))
    def record_condition_failure(recorder: Any, adapter: AnthropicModelAdapter, exc: Exception) -> dict[str, Any]:
        if isinstance(exc, BudgetExhausted):
            status = "budget_exhausted"
        elif isinstance(exc, urllib.error.HTTPError) and exc.code == 401:
            status = "authentication_rejected"
        else:
            status = getattr(exc, "status", "model_error")
        usage = dict(adapter.usage)
        recorder.record_api_usage(usage)
        outcome = {
            "status": status,
            "terminal_state": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "model_calls": usage.get("model_calls", 0),
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "estimated_cost_usd": usage.get("actual_cost_usd", 0.0),
        }
        if isinstance(exc, urllib.error.HTTPError):
            outcome["provider_http_status"] = exc.code
            outcome["provider_reported_usage"] = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0} if exc.code == 401 else None
            if getattr(adapter, "last_provider_error", None) is not None:
                outcome["provider_diagnostics"] = adapter.last_provider_error
        recorder.event("run_error", role="controller", payload=outcome, visible_to=["controller"])
        recorder.finish(status, outcome)
        return outcome

    def run_condition_failure(recorder: Any, adapter: AnthropicModelAdapter, exc: Exception, role: str) -> tuple[dict[str, Any], int]:
        outcome = team_controller.recover_structured_candidate(role, getattr(exc, "status", type(exc).__name__), status="controller_recovered", allowed_stages={"team.programmer_execute", "team.correction"}) if isinstance(exc, ModelResponseError) else None
        if outcome is None:
            outcome = record_condition_failure(recorder, adapter, exc)
        return outcome, 0 if outcome["status"] == "authentication_rejected" else 1

    def run_baseline_condition() -> dict[str, Any]:
        baseline_adapter = AnthropicModelAdapter(model_id=model_id, ledger=ledger)
        baseline_recorder = build_recorder(output_root, "baseline", question, repo_root / "flights.csv", limits, model_id=model_id, run_kind=run_kind, configuration_revision=configuration_revision, preflight=preflight)
        baseline_controller = SharedController(repo_root / "flights.csv", question, profile, dictionary, key, executor, baseline_recorder, limits)
        try:
            return baseline_controller.run_baseline(baseline_adapter)
        except Exception as exc:
            baseline = baseline_controller.recover_structured_candidate("baseline", getattr(exc, "status", type(exc).__name__), status="controller_recovered", allowed_stages={"baseline.inspect", "baseline.execute", "baseline.self_check"}) if isinstance(exc, ModelResponseError) else None
            return baseline if baseline is not None else record_condition_failure(baseline_recorder, baseline_adapter, exc)

    baseline = None
    if baseline_only or baseline_first:
        baseline = run_baseline_condition()
        if baseline_only:
            print(json.dumps({"status": "completed" if baseline.get("terminal_state") == "complete" else baseline.get("status", "baseline_incomplete"), "preflight": preflight, "team": None, "baseline": baseline, "spending": ledger.display_state()}, indent=2))
            return 0 if baseline.get("terminal_state") == "complete" else 1
        if baseline.get("status") in {"authentication_rejected", "budget_exhausted"}:
            print(json.dumps({"status": baseline.get("status", "baseline_incomplete"), "preflight": preflight, "team": None, "baseline": baseline, "spending": ledger.display_state()}, indent=2))
            return 1

    team_adapter = AnthropicModelAdapter(model_id=model_id, ledger=ledger)
    team_recorder = build_recorder(output_root, "team", question, repo_root / "flights.csv", limits, model_id=model_id, run_kind=run_kind, configuration_revision=configuration_revision, preflight=preflight)
    team_controller = SharedController(repo_root / "flights.csv", question, profile, dictionary, key, executor, team_recorder, limits)
    try:
        team = team_controller.run_team(team_adapter)
    except Exception as exc:
        team, exit_code = run_condition_failure(team_recorder, team_adapter, exc, "programmer")
        print(json.dumps({"status": team["status"], "preflight": preflight, "team": team, "baseline": baseline, "spending": ledger.display_state()}, indent=2))
        return exit_code

    team_scored = any(
        isinstance(team.get(label), dict) and team[label].get("score") is not None
        for label in ("provisional", "final")
    )
    team_reached_verdict = team.get("verdict") in {"approve", "unresolved"}
    if not (team_scored and team_reached_verdict):
        if run_kind == "live-v2" and baseline is None and team.get("status") not in {"authentication_rejected", "budget_exhausted"}:
            baseline = run_baseline_condition()
        print(json.dumps({"status": team.get("status", "team_incomplete"), "preflight": preflight, "team": team, "baseline": baseline, "spending": ledger.display_state()}, indent=2))
        return 1

    if baseline is None:
        baseline = run_baseline_condition()
    print(json.dumps({"status": "completed", "preflight": preflight, "team": team, "baseline": baseline, "spending": ledger.display_state()}, indent=2))
    return 0 if baseline.get("status") not in {"authentication_rejected", "model_error"} else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CMPSC 448 offline milestone")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify-dataset", help="verify local CSV and write manifest/dictionary")
    verify.add_argument("--csv", default=str(REPO_ROOT / "flights.csv"))
    verify.add_argument("--manifest", default=str(REPO_ROOT / "data" / "manifest.json"))
    verify.add_argument("--dictionary", default=str(REPO_ROOT / "data" / "dictionary.json"))

    key = subparsers.add_parser("generate-key", help="generate private reference answers from local CSV")
    key.add_argument("--csv", default=str(REPO_ROOT / "flights.csv"))
    key.add_argument("--questions", default=str(REPO_ROOT / "benchmark" / "questions.json"))
    key.add_argument("--key", default=str(REPO_ROOT / "benchmark" / "private" / "reference_answer_key.json"))

    checks = subparsers.add_parser("run-checks", help="run evaluator, fixture, SQL, and real-data checks")
    checks.add_argument("--csv", default=str(REPO_ROOT / "flights.csv"))
    checks.add_argument("--questions", default=str(REPO_ROOT / "benchmark" / "questions.json"))
    checks.add_argument("--key", default=str(REPO_ROOT / "benchmark" / "private" / "reference_answer_key.json"))

    demo = subparsers.add_parser("offline-demo", help="run scripted baseline/team workflows and controller regressions")
    demo.add_argument("--repo-root", default=str(REPO_ROOT))
    demo.add_argument("--output-root", default=str(REPO_ROOT / "runs" / "offline"))

    real = subparsers.add_parser("real-worker-demo", help="required P02 container-worker verification; nonzero if unavailable or incorrect")
    real.add_argument("--repo-root", default=str(REPO_ROOT))
    real.add_argument("--output-root", default=str(REPO_ROOT / "runs" / "real-worker"))

    subparsers.add_parser("anthropic-offline-check", help="verify Anthropic adapter with synthetic responses and zero requests")
    prepare_v2 = subparsers.add_parser("prepare-v2-questions", help="derive the V2 public question set without private reference values")
    prepare_v2.add_argument("--repo-root", default=str(REPO_ROOT))
    prepare_v2.add_argument("--output", default=str(REPO_ROOT / "benchmark" / "questions_v2.json"))
    freeze = subparsers.add_parser("freeze-config", help="record the public scored-run configuration without private answers")
    freeze.add_argument("--repo-root", default=str(REPO_ROOT))
    freeze.add_argument("--output", default=str(REPO_ROOT / "runs" / "scored" / "frozen_config.json"))
    freeze.add_argument("--model", default="claude-haiku-4-5-20251001")
    freeze.add_argument("--questions", default=str(REPO_ROOT / "benchmark" / "questions.json"))
    freeze.add_argument("--revision", default=FROZEN_CONFIGURATION_REVISION)
    live = subparsers.add_parser("live-pair", help="run one paid live baseline/team pair after worker preflight")
    live.add_argument("--repo-root", default=str(REPO_ROOT))
    live.add_argument("--output-root", default=str(REPO_ROOT / "runs" / "live-pilot"))
    live.add_argument("--question", default="P01", choices=["P01", "P02", *[f"Q{index:02d}" for index in range(1, 13)]])
    live.add_argument("--model", default="claude-haiku-4-5-20251001")
    live.add_argument("--spending", default=str(REPO_ROOT / "runs" / "spending.json"))
    live.add_argument("--baseline-only", action="store_true", help="run only the baseline condition")
    live.add_argument("--baseline-first", action="store_true", help="run the baseline before the team condition")
    v2live = subparsers.add_parser("live-v2-pair", help="run one V2 paid baseline/team pair after worker preflight")
    v2live.add_argument("--repo-root", default=str(REPO_ROOT))
    v2live.add_argument("--output-root", default=str(REPO_ROOT / "runs" / "v2"))
    v2live.add_argument("--question", required=True)
    v2live.add_argument("--model", default="claude-haiku-4-5-20251001")
    v2live.add_argument("--spending", default=str(REPO_ROOT / "runs" / "spending.json"))
    v2live.add_argument("--questions", default=str(REPO_ROOT / "benchmark" / "questions_v2.json"))
    v2live.add_argument("--key", default=str(REPO_ROOT / "benchmark" / "private" / "reference_answer_key_v2.json"))
    v2live.add_argument("--baseline-only", action="store_true")
    v2live.add_argument("--baseline-first", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "verify-dataset":
        return verify_dataset(Path(args.csv), Path(args.manifest), Path(args.dictionary))
    if args.command == "generate-key":
        return generate_key(Path(args.csv), Path(args.questions), Path(args.key))
    if args.command == "offline-demo":
        return run_offline_demo(Path(args.repo_root), Path(args.output_root))
    if args.command == "real-worker-demo":
        return run_required_real_worker(Path(args.repo_root), Path(args.output_root))
    if args.command == "anthropic-offline-check":
        return run_anthropic_offline_check()
    if args.command == "prepare-v2-questions":
        return prepare_v2_questions(Path(args.repo_root), Path(args.output))
    if args.command == "freeze-config":
        freeze_configuration.questions_path = Path(args.questions)
        freeze_configuration.configuration_revision = args.revision
        return freeze_configuration(Path(args.repo_root), Path(args.output), args.model)
    if args.command == "live-pair":
        return run_live_pair(Path(args.repo_root), Path(args.output_root), args.question, args.model, Path(args.spending), baseline_only=args.baseline_only, baseline_first=args.baseline_first)
    if args.command == "live-v2-pair":
        return run_live_pair(Path(args.repo_root), Path(args.output_root), args.question, args.model, Path(args.spending), baseline_only=args.baseline_only, baseline_first=args.baseline_first, questions_path=Path(args.questions), key_path=Path(args.key), run_kind="live-v2", configuration_revision="v2-freeze-v1")
    return run_checks(Path(args.csv), Path(args.questions), Path(args.key))


if __name__ == "__main__":
    raise SystemExit(main())

