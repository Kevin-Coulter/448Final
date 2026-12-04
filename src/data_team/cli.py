"""Command-line entry points for the offline milestone."""

from __future__ import annotations

import argparse
import json
import urllib.error
from pathlib import Path
from typing import Any

from .data import load_flights, profile_dataset
from .dictionary import build_dictionary


REPO_ROOT = Path(__file__).resolve().parents[2]
DEVELOPMENT_CONFIGURATION_REVISION = "post-fix-development-v1"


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


def run_live_pair(repo_root: Path, output_root: Path, question_id: str, model_id: str, spending_path: Path, *, baseline_only: bool = False, baseline_first: bool = False) -> int:
    from .anthropic_adapter import AnthropicModelAdapter, BudgetExhausted, ModelResponseError, SpendingLedger
    from .controller import SharedController, build_recorder
    from benchmark.evaluator import load_key
    from .offline_demo import _load_public
    from .tools import IsolatedPythonExecutor, ResourceLimits

    question, profile, dictionary = _load_public(repo_root, question_id)
    limits = ResourceLimits()
    executor = IsolatedPythonExecutor(repo_root / "flights.csv", limits)
    if not executor.backend.get("available"):
        preflight = {"passed": False, "reason": executor.backend.get("reason", "worker unavailable"), "api_calls": 0}
    else:
        probe = executor.execute("print({'pandas_ok': bool(df['dest'].notna().any())})")
        preflight = {"passed": probe.status == "success" and "pandas_ok" in str(probe.actual_output), "result": probe.as_dict(), "api_calls": 0}
    if not preflight["passed"]:
        print(json.dumps({"status": "preflight_failed", "preflight": preflight, "api_calls": 0, "api_cost_usd": 0.0}, indent=2))
        return 2
    ledger = SpendingLedger(spending_path)
    key = load_key(repo_root / "benchmark" / "private" / "reference_answer_key.json")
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
        baseline_recorder = build_recorder(output_root, "baseline", question, repo_root / "flights.csv", limits, model_id=model_id, run_kind="live-pilot", configuration_revision=DEVELOPMENT_CONFIGURATION_REVISION)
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
    team_recorder = build_recorder(output_root, "team", question, repo_root / "flights.csv", limits, model_id=model_id, run_kind="live-pilot", configuration_revision=DEVELOPMENT_CONFIGURATION_REVISION)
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
        print(json.dumps({"status": team.get("status", "team_incomplete"), "preflight": preflight, "team": team, "baseline": None, "spending": ledger.display_state()}, indent=2))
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
    live = subparsers.add_parser("live-pair", help="run one paid live baseline/team pair after worker preflight")
    live.add_argument("--repo-root", default=str(REPO_ROOT))
    live.add_argument("--output-root", default=str(REPO_ROOT / "runs" / "live-pilot"))
    live.add_argument("--question", default="P01", choices=["P01", "P02"])
    live.add_argument("--model", default="claude-haiku-4-5-20251001")
    live.add_argument("--spending", default=str(REPO_ROOT / "runs" / "spending.json"))
    live.add_argument("--baseline-only", action="store_true", help="run only the baseline condition")
    live.add_argument("--baseline-first", action="store_true", help="run the baseline before the team condition")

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
    if args.command == "live-pair":
        return run_live_pair(Path(args.repo_root), Path(args.output_root), args.question, args.model, Path(args.spending), baseline_only=args.baseline_only, baseline_first=args.baseline_first)
    return run_checks(Path(args.csv), Path(args.questions), Path(args.key))


if __name__ == "__main__":
    raise SystemExit(main())

