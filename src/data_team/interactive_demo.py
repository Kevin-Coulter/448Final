"""Local browser demo for one interactive analyst/programmer/reviewer run.

The server is intentionally small and uses only the Python standard library.
It exposes the recorder's append-only event log to a localhost-only browser
client; it never accepts model output from the browser.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .anthropic_adapter import AnthropicModelAdapter, BudgetExhausted, ModelResponseError, SpendingLedger
from .controller import SharedController, build_recorder
from .data import load_flights, profile_dataset
from .dictionary import build_dictionary
from .scripted import ScriptedModelAdapter
from .tools import DeterministicToolExecutor, IsolatedPythonExecutor, ResourceLimits, run_worker_preflight


EXAMPLE_QUESTION = "Which origin airport had the highest average departure delay in 2013, and what was its average delay in minutes?"
DEFAULT_OUTPUT_ROOT = Path("runs") / "ta-interactive"


def _json_response(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _example_actions() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    programmer_code = """observed = df.dropna(subset=['dep_delay'])
means = observed.groupby('origin')['dep_delay'].mean().sort_values(ascending=False)
rows = [{'origin': str(origin), 'average_dep_delay_minutes': round(float(value), 2), 'observed_flights': int((observed['origin'] == origin).sum())} for origin, value in means.items()]
winner = rows[0]
print(json.dumps({'answer': {'origin_airport': winner['origin'], 'average_dep_delay_minutes': winner['average_dep_delay_minutes']}, 'evidence': {'rows': rows, 'missing_delay_policy': 'Exclude flights with missing dep_delay from the averages.'}}))"""
    reviewer_code = """observed = df.dropna(subset=['dep_delay'])
means = observed.groupby('origin')['dep_delay'].mean().sort_values(ascending=False)
rows = [{'origin': str(origin), 'average_dep_delay_minutes': round(float(value), 2), 'observed_flights': int((observed['origin'] == origin).sum())} for origin, value in means.items()]
winner = rows[0]
print(json.dumps({'answer': {'origin_airport': winner['origin'], 'average_dep_delay_minutes': winner['average_dep_delay_minutes']}, 'evidence': {'rows': rows, 'missing_delay_policy': 'Exclude flights with missing dep_delay from the averages.'}}))"""
    candidate = {"answer": {"origin_airport": "EWR", "average_dep_delay_minutes": 15.11}, "evidence": {"rows": [{"origin": "EWR", "average_dep_delay_minutes": 15.11, "observed_flights": 117596}, {"origin": "JFK", "average_dep_delay_minutes": 12.11, "observed_flights": 109416}, {"origin": "LGA", "average_dep_delay_minutes": 10.35, "observed_flights": 101509}], "missing_delay_policy": "Exclude flights with missing dep_delay from the averages."}}
    independent = json.dumps(candidate, sort_keys=True)
    return [
        {"stage": "team.analyst_plan", "plan": {"interpretation": "Compare mean recorded dep_delay by origin; missing dep_delay is excluded because there is no observed delay to average.", "goal": "Find the maximum airport mean and report the winning airport plus all grouped evidence.", "steps": ["Drop rows with missing dep_delay.", "Group by origin and calculate the mean in minutes.", "Sort descending and retain a bounded row per airport."], "output_format": "One JSON object with answer and evidence."}},
        {"stage": "team.programmer_execute", "code": programmer_code},
        {"stage": "team.programmer_submit_provisional", "execution_id": "offline-programmer"},
        {"stage": "team.reviewer_before_disclosure", "independent_check": "Recompute the airport means independently, excluding missing dep_delay, and commit the complete answer/evidence candidate before seeing the programmer work.", "code": reviewer_code},
        {"stage": "team.reviewer_compare", "independent_execution_id": "offline-reviewer", "candidate_execution_id": "offline-programmer", "matches": True, "explanation": "The independently executed grouped means, winning airport, missing-value policy, and bounded evidence rows agree with the programmer candidate.", "correct_candidate": "programmer"},
        {"stage": "team.reviewer_verdict", "decision": "approve"},
    ], candidate


def _baseline_example_actions() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    code = """observed = df.dropna(subset=['dep_delay'])
means = observed.groupby('origin')['dep_delay'].mean().sort_values(ascending=False)
rows = [{'origin': str(origin), 'average_dep_delay_minutes': round(float(value), 2), 'observed_flights': int((observed['origin'] == origin).sum())} for origin, value in means.items()]
winner = rows[0]
print(json.dumps({'answer': {'origin_airport': winner['origin'], 'average_dep_delay_minutes': winner['average_dep_delay_minutes']}, 'evidence': {'rows': rows, 'missing_delay_policy': 'Exclude flights with missing dep_delay from the averages.'}}))"""
    check_code = """observed = df.dropna(subset=['dep_delay'])
print(json.dumps({'checked_rows': int(len(observed)), 'checked_groups': int(observed['origin'].nunique())}))"""
    candidate = {"answer": {"origin_airport": "EWR", "average_dep_delay_minutes": 15.11}, "evidence": {"rows": [{"origin": "EWR", "average_dep_delay_minutes": 15.11, "observed_flights": 117596}, {"origin": "JFK", "average_dep_delay_minutes": 12.11, "observed_flights": 109416}, {"origin": "LGA", "average_dep_delay_minutes": 10.35, "observed_flights": 101509}], "missing_delay_policy": "Exclude flights with missing dep_delay from the averages."}}
    return [
        {"stage": "baseline.inspect", "action": "continue"},
        {"stage": "baseline.execute", "code": code},
        {"stage": "baseline.submit_provisional", "from_execution": "first"},
        {"stage": "baseline.self_check", "code": check_code},
        {"stage": "baseline.submit_final", "from_execution": "first"},
    ], candidate


def _interactive_question(prompt: str) -> dict[str, Any]:
    return {
        "id": "interactive",
        "prompt": prompt,
        "interactive": True,
        "workflow_revision": "v2",
        "public_definitions": [
            "Use the supplied 2013 NYC flights table only.",
            "State how missing values, ties, and the denominator or eligibility rule were handled.",
            "Keep answer and evidence compact: answer may contain scalar, grouped, or ranked values; evidence should contain bounded aggregates or keyed rows.",
            "If the dataset cannot answer the question, state the limitation honestly instead of fabricating a value.",
        ],
        "output_contract": {
            "answer_fields": [],
            "evidence_fields": [],
            "public_submission_format": "Return one JSON object with answer and evidence objects. Both answer and evidence must be JSON objects: use named answer fields for scalar values, and put grouped or ranked rows under answer.rows or another named answer field; never use a bare list as answer. Include units, assumptions, and bounded evidence sufficient for another analyst to check the result.",
        },
    }


class _DelayedAdapter:
    def __init__(self, adapter: Any, pause_seconds: float) -> None:
        self.adapter = adapter
        self.pause_seconds = pause_seconds

    @property
    def usage(self) -> dict[str, Any]:
        return getattr(self.adapter, "usage", {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "actual_cost_usd": 0.0})

    @property
    def last_tool_results(self) -> list[dict[str, Any]]:
        return getattr(self.adapter, "last_tool_results", [])

    def next(self, stage: str, context: dict[str, Any] | None = None, tool_dispatch: Any = None) -> dict[str, Any]:
        time.sleep(self.pause_seconds)
        return self.adapter.next(stage, context, tool_dispatch)


class _DelayedExecutor:
    backend = {"available": True, "backend": "deterministic-test-stub", "reason": None}

    def __init__(self, executor: Any, pause_seconds: float) -> None:
        self.executor = executor
        self.pause_seconds = pause_seconds

    def execute(self, code: str) -> Any:
        time.sleep(self.pause_seconds)
        return self.executor.execute(code)


class DemoApp:
    def __init__(self, repo_root: Path, *, offline: bool, output_root: Path = DEFAULT_OUTPUT_ROOT, pause_seconds: float = 0.8) -> None:
        self.repo_root = repo_root.resolve()
        self.offline = offline
        self.output_root = (self.repo_root / output_root).resolve() if not output_root.is_absolute() else output_root.resolve()
        self.pause_seconds = pause_seconds
        self.csv_path = self.repo_root / "flights.csv"
        self.limits = ResourceLimits()
        self.lock = threading.Lock()
        self.active_session_id: str | None = None
        self.active_run_id: str | None = None  # compatibility alias for the primary team run

    def _manifest(self, run_id: str) -> dict[str, Any]:
        return _read_json(self.output_root / run_id / "manifest.json", {})

    def _events(self, run_id: str) -> list[dict[str, Any]]:
        path = self.output_root / run_id / "events.jsonl"
        events: list[dict[str, Any]] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except OSError:
            pass
        return events

    def snapshot(self, run_id: str) -> dict[str, Any]:
        manifest = self._manifest(run_id)
        if not manifest:
            with self.lock:
                if self.active_run_id == run_id:
                    return {"run_id": run_id, "active": True, "manifest": {"status": "running"}, "events": []}
        return {"run_id": run_id, "active": manifest.get("status") == "running", "manifest": manifest, "events": self._events(run_id)}

    def _session_path(self, session_id: str) -> Path:
        return self.output_root / f"{session_id}.json"

    def session_snapshot(self, session_id: str) -> dict[str, Any]:
        session = _read_json(self._session_path(session_id), {})
        if not session:
            return {"session_id": session_id, "active": False, "team": {}, "baseline": {}}
        team = self.snapshot(session["team_run_id"])
        baseline = self.snapshot(session["baseline_run_id"])
        return {
            "session_id": session_id,
            "run_id": session["team_run_id"],
            "baseline_run_id": session["baseline_run_id"],
            "question": session.get("question"),
            "active": team.get("active", False) or baseline.get("active", False),
            "team": team,
            "baseline": baseline,
        }

    def active_snapshot(self) -> dict[str, Any] | None:
        with self.lock:
            session_id = self.active_session_id
        if not session_id:
            return None
        return self.session_snapshot(session_id)

    def start(self, prompt: str, mode: str) -> tuple[int, dict[str, Any]]:
        prompt = prompt.strip()
        if not prompt:
            return 400, {"error": "Enter a question before asking the team."}
        if mode not in {"offline", "live"}:
            return 400, {"error": "Unknown demo mode."}
        if self.offline and prompt != EXAMPLE_QUESTION:
            return 400, {"error": "Offline scripted rehearsal supports the clickable departure-delay example only. Use live mode for an original question."}
        with self.lock:
            if self.active_session_id:
                active = self.session_snapshot(self.active_session_id)
                if active.get("active"):
                    return 409, {"error": "A team and baseline run are already active.", "run_id": active.get("run_id"), "session_id": self.active_session_id}
            question = _interactive_question(prompt)
            run_kind = "interactive-offline" if self.offline else "interactive-live"
            model_id = "scripted-offline" if self.offline else "claude-haiku-4-5-20251001"
            team_recorder = build_recorder(self.output_root, "team-interactive", question, self.csv_path, self.limits, model_id=model_id, run_kind=run_kind, configuration_revision="interactive-demo-v1")
            baseline_recorder = build_recorder(self.output_root, "baseline-interactive", question, self.csv_path, self.limits, model_id=model_id, run_kind=run_kind, configuration_revision="interactive-demo-v1")
            session_id = f"session-interactive-{uuid.uuid4().hex[:10]}"
            self._session_path(session_id).write_text(json.dumps({"session_id": session_id, "question": prompt, "team_run_id": team_recorder.run_id, "baseline_run_id": baseline_recorder.run_id}, indent=2) + "\n", encoding="utf-8")
            self.active_session_id = session_id
            self.active_run_id = team_recorder.run_id
        threading.Thread(target=self._run_pair, args=(session_id, team_recorder, baseline_recorder, question, mode), name=f"interactive-{session_id}", daemon=True).start()
        return 202, {"run_id": team_recorder.run_id, "baseline_run_id": baseline_recorder.run_id, "session_id": session_id, "question": prompt, "mode": mode}

    def _run_condition(self, recorder: Any, question: dict[str, Any], mode: str, condition: str, profile: dict[str, Any], dictionary: dict[str, Any]) -> None:
        adapter: Any = None
        try:
            if mode == "offline":
                if condition == "team":
                    actions, candidate = _example_actions()
                    results = [{"status": "success", "actual_output": json.dumps(candidate), "execution_id": "offline-programmer"}, {"status": "success", "actual_output": json.dumps(candidate), "execution_id": "offline-reviewer"}]
                else:
                    actions, candidate = _baseline_example_actions()
                    results = [{"status": "success", "actual_output": json.dumps(candidate), "execution_id": "offline-baseline"}, {"status": "success", "actual_output": json.dumps({"checked_rows": 328521, "checked_groups": 3}), "execution_id": "offline-baseline-check"}]
                executor = _DelayedExecutor(DeterministicToolExecutor(results), self.pause_seconds)
                adapter = _DelayedAdapter(ScriptedModelAdapter(actions), self.pause_seconds)
                preflight = {"passed": True, "mode": "scripted rehearsal", "worker": "deterministic offline fixture", "api_calls": 0}
            else:
                executor = IsolatedPythonExecutor(self.csv_path, self.limits)
                preflight = run_worker_preflight(executor, expected_data_sha256=profile["sha256"], expected_row_count=profile["checks"]["row_count"]["expected"])
                adapter = AnthropicModelAdapter(model_id="claude-haiku-4-5-20251001", ledger=SpendingLedger(self.repo_root / "runs" / "spending.json"))
            recorder.manifest["preflight"] = preflight
            recorder._write_manifest()
            recorder.event("preflight", role="controller", payload=preflight, visible_to=["controller"])
            if not preflight.get("passed"):
                outcome = {"status": "preflight_failed", "terminal_state": "failed", "error": preflight.get("reason", "worker preflight failed"), "recoverable_errors": [{"kind": "preflight", "error": preflight.get("reason")}]} 
                recorder.event("run_error", role="controller", payload=outcome, visible_to=["controller"])
                recorder.finish("preflight_failed", outcome)
                return
            controller = SharedController(self.csv_path, question, profile, dictionary, {}, executor, recorder, self.limits)
            outcome = controller.run_team(adapter) if condition == "team" else controller.run_baseline(adapter)
            if hasattr(adapter, "usage"):
                recorder.record_api_usage(adapter.usage)
            if mode == "offline":
                recorder.manifest["outcome"]["scoring_note"] = "Scripted rehearsal; no API request and no benchmark accuracy assignment."
                recorder._write_manifest()
        except Exception as exc:
            if adapter is not None and hasattr(adapter, "usage"):
                recorder.record_api_usage(adapter.usage)
            outcome = {"status": getattr(exc, "status", "demo_error"), "terminal_state": "failed", "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, BudgetExhausted):
                outcome["explanation"] = "The spending ledger refused the next model request before it was sent."
            elif isinstance(exc, ModelResponseError):
                outcome["explanation"] = "The model response did not satisfy the controller's stage contract."
            recorder.event("run_error", role="controller", payload=outcome, visible_to=["controller"])
            recorder.finish(outcome["status"], outcome)
        finally:
            pass

    def _run_pair(self, session_id: str, team_recorder: Any, baseline_recorder: Any, question: dict[str, Any], mode: str) -> None:
        try:
            try:
                profile = _read_json(self.repo_root / "data" / "manifest.json", None) or profile_dataset(self.csv_path)
                dictionary = _read_json(self.repo_root / "data" / "dictionary.json", None) or build_dictionary(load_flights(self.csv_path))
            except Exception as exc:
                for recorder in (team_recorder, baseline_recorder):
                    outcome = {"status": "demo_error", "terminal_state": "failed", "error": f"{type(exc).__name__}: {exc}"}
                    recorder.event("run_error", role="controller", payload=outcome, visible_to=["controller"])
                    recorder.finish("demo_error", outcome)
                return
            # Keep the team first so the TA sees the analyst start immediately;
            # the baseline then runs through the real single-agent controller.
            self._run_condition(team_recorder, question, mode, "team", profile, dictionary)
            self._run_condition(baseline_recorder, question, mode, "baseline", profile, dictionary)
        finally:
            with self.lock:
                if self.active_session_id == session_id:
                    self.active_session_id = None
                    self.active_run_id = None


class _Handler(BaseHTTPRequestHandler):
    server_version = "CMPSC448Interactive/1.0"

    @property
    def app(self) -> DemoApp:
        return self.server.app  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (Path(__file__).parent / "static" / "interactive.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if parsed.path == "/api/active":
            _json_response(self, self.app.active_snapshot() or {"run_id": None})
            return
        if parsed.path.startswith("/api/sessions/"):
            session_id = unquote(parsed.path.removeprefix("/api/sessions/"))
            if "/" in session_id or not session_id:
                _json_response(self, {"error": "Invalid session ID."}, 400)
            else:
                snapshot = self.app.session_snapshot(session_id)
                if not snapshot.get("team", {}).get("manifest"):
                    _json_response(self, {"error": "Session not found."}, 404)
                else:
                    _json_response(self, snapshot)
            return
        if parsed.path.startswith("/api/runs/"):
            run_id = unquote(parsed.path.removeprefix("/api/runs/"))
            if "/" in run_id or not run_id:
                _json_response(self, {"error": "Invalid run ID."}, 400)
            else:
                snapshot = self.app.snapshot(run_id)
                if not snapshot["manifest"]:
                    _json_response(self, {"error": "Run not found."}, 404)
                else:
                    _json_response(self, snapshot)
            return
        _json_response(self, {"error": "Not found."}, 404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/runs":
            _json_response(self, {"error": "Not found."}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
        except (ValueError, json.JSONDecodeError):
            _json_response(self, {"error": "Request body must be JSON."}, 400)
            return
        mode = "offline" if self.app.offline else "live"
        status, response = self.app.start(str(payload.get("question", "")), mode)
        _json_response(self, response, status)

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[demo] {self.address_string()} - {format % args}")


def serve(repo_root: Path, *, offline: bool, host: str, port: int, output_root: Path) -> None:
    app = DemoApp(repo_root, offline=offline, output_root=output_root)
    server = ThreadingHTTPServer((host, port), _Handler)
    server.app = app  # type: ignore[attr-defined]
    print(f"CMPSC 448 interactive demo ({'SCRIPTED REHEARSAL' if offline else 'LIVE'})")
    print(f"Listening at http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping interactive demo.")
    finally:
        server.shutdown()
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CMPSC 448 localhost interactive team demo")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--offline", action="store_true", help="scripted rehearsal; supports only the clickable example")
    args = parser.parse_args(argv)
    serve(Path(args.repo_root), offline=args.offline, host=args.host, port=args.port, output_root=Path(args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
