import json
import tempfile
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from data_team.controller import SharedController, build_recorder
from data_team.data import load_flights, profile_dataset
from data_team.dictionary import build_dictionary
from data_team.anthropic_adapter import AnthropicModelAdapter
from data_team.interactive_demo import DemoApp, EXAMPLE_QUESTION, _Handler, _interactive_question
from data_team.tools import DeterministicToolExecutor, ResourceLimits


class ObservedRetryAdapter:
    """Offline adapter matching the saved live trace: error, then success."""

    def __init__(self, comparison_matches=True):
        self.comparison_matches = comparison_matches
        self.last_tool_results = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "actual_cost_usd": 0.0}

    def next(self, stage, context=None, tool_dispatch=None):
        if stage == "team.analyst_plan":
            return {"stage": stage, "plan": {"goal": "Count recorded departures by origin and state the dataset limitation.", "steps": ["Group by origin.", "Rank the counts.", "Explain that inbound traffic is not observed."], "output_format": "answer and evidence"}}
        if stage == "team.programmer_execute":
            tool_dispatch("execute_python", {"code": "import pandas as pd"})
            tool_dispatch("execute_python", {"code": "print(json.dumps({'answer': {'airport': 'EWR'}, 'evidence': {'rows': []}}))"})
            return {"stage": stage, "execution_id": "programmer-success"}
        if stage == "team.programmer_submit_provisional":
            return {"stage": stage, "execution_id": "programmer-success"}
        if stage == "team.reviewer_before_disclosure":
            tool_dispatch("execute_python", {"code": "import pandas as pd"})
            tool_dispatch("execute_python", {"code": "print(json.dumps({'answer': {'airport': 'EWR'}, 'evidence': {'rows': []}}))"})
            return {"stage": stage, "independent_check": "Recompute the grouped result independently.", "execution_id": "reviewer-success"}
        if stage == "team.reviewer_compare":
            action = {"stage": stage, "independent_execution_id": "reviewer-success", "candidate_execution_id": "programmer-success", "matches": self.comparison_matches, "explanation": "The executed candidates were compared."}
            if not self.comparison_matches:
                # Deliberately reproduce the original malformed disagreement
                # so the controller must take its incomplete-review fallback.
                return action
            action["correct_candidate"] = "programmer"
            return action
        if stage == "team.reviewer_verdict":
            return {"stage": stage, "decision": "approve"}
        raise AssertionError(f"unexpected stage {stage}")


class OneResponseTransport:
    def __init__(self):
        self.requests = []

    def create(self, payload, api_key):
        self.requests.append(payload)
        return {"stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}, "content": [{"type": "text", "text": json.dumps({"stage": "team.reviewer_before_disclosure", "independent_check": "recompute independently"})}]}


class SubmissionRecoveryAdapter:
    def __init__(self):
        self.last_tool_results = []
        self.retry_seen = False
        self.usage = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0, "actual_cost_usd": 0.0}

    def next(self, stage, context=None, tool_dispatch=None):
        if stage == "team.analyst_plan":
            return {"stage": stage, "plan": {"goal": "Return grouped counts.", "steps": ["Group by airport."], "output_format": "answer and evidence objects"}}
        if stage == "team.programmer_execute":
            tool_dispatch("execute_python", {"code": "print(json.dumps({'answer': [{'airport': 'EWR'}], 'evidence': {}}))"})
            return {"stage": stage, "execution_id": "invalid-initial"}
        if stage == "team.programmer_submit_provisional":
            if not self.retry_seen:
                self.retry_seen = True
                return {"stage": stage, "execution_id": "invalid-initial"}
            tool_dispatch("execute_python", {"code": "print(json.dumps({'answer': {'rows': [{'airport': 'EWR'}]}, 'evidence': {'rows': [{'airport': 'EWR'}]}}))"})
            return {"stage": stage, "execution_id": "valid-retry"}
        if stage == "team.reviewer_before_disclosure":
            tool_dispatch("execute_python", {"code": "print(json.dumps({'answer': {'rows': [{'airport': 'EWR'}]}, 'evidence': {'rows': [{'airport': 'EWR'}]}}))"})
            return {"stage": stage, "independent_check": "Recompute grouped counts.", "execution_id": "reviewer-valid"}
        if stage == "team.reviewer_compare":
            return {"stage": stage, "independent_execution_id": "reviewer-valid", "candidate_execution_id": "valid-retry", "matches": True, "explanation": "The candidates match.", "correct_candidate": "programmer"}
        if stage == "team.reviewer_verdict":
            return {"stage": stage, "decision": "approve"}
        raise AssertionError(f"unexpected stage {stage}")


def run_retry_fixture(root, comparison_matches=True):
    repo = Path(__file__).parents[1]
    question = _interactive_question("What is the highest traffic airport in the new york area?")
    profile = profile_dataset(repo / "flights.csv")
    dictionary = build_dictionary(load_flights(repo / "flights.csv"))
    candidate = {"answer": {"highest_traffic_airport": "EWR"}, "evidence": {"rows": [{"airport": "EWR", "departures": 120835}], "dataset_limitation": "Inbound traffic is not observed."}}
    executor = DeterministicToolExecutor([
        {"status": "error", "errors": "ImportError: __import__ not found", "execution_id": "programmer-failure"},
        {"status": "success", "actual_output": json.dumps(candidate), "execution_id": "programmer-success"},
        {"status": "error", "errors": "NameError: name 'hasattr' is not defined", "execution_id": "reviewer-failure"},
        {"status": "success", "actual_output": json.dumps(candidate), "execution_id": "reviewer-success"},
    ])
    recorder = build_recorder(root, "team-interactive", question, repo / "flights.csv", ResourceLimits())
    controller = SharedController(repo / "flights.csv", question, profile, dictionary, {}, executor, recorder, ResourceLimits())
    outcome = controller.run_team(ObservedRetryAdapter(comparison_matches))
    return recorder, outcome


class InteractiveDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name) / "runs"
        self.app = DemoApp(Path(__file__).parents[1], offline=True, output_root=self.output, pause_seconds=0.18)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.app = self.app
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        deadline = time.time() + 10
        while time.time() < deadline:
            with self.app.lock:
                active = self.app.active_run_id
            if not active:
                break
            time.sleep(0.05)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def request(self, method, path, payload=None):
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        body = json.dumps(payload).encode() if payload is not None else None
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
        response = connection.getresponse()
        data = json.loads(response.read().decode())
        connection.close()
        return response.status, data

    def test_live_events_refresh_duplicate_and_order(self):
        status, created = self.request("POST", "/api/runs", {"question": EXAMPLE_QUESTION})
        self.assertEqual(status, 202)
        run_id = created["run_id"]
        self.assertIn("session_id", created)
        self.assertIn("baseline_run_id", created)

        duplicate_status, duplicate = self.request("POST", "/api/runs", {"question": EXAMPLE_QUESTION})
        self.assertEqual(duplicate_status, 409)
        self.assertEqual(duplicate["run_id"], run_id)

        observed_active_analyst = False
        terminal = None
        for _ in range(100):
            get_status, snapshot = self.request("GET", f"/api/runs/{run_id}")
            self.assertEqual(get_status, 200)
            if snapshot["active"] and any(e["event_type"] == "stage_started" and e["payload"].get("stage") == "team.analyst_plan" for e in snapshot["events"]):
                observed_active_analyst = True
            if not snapshot["active"]:
                terminal = snapshot
                break
            time.sleep(0.08)
        self.assertTrue(observed_active_analyst, "the analyst stage must be observable before completion")
        self.assertIsNotNone(terminal)
        types = [e["event_type"] for e in terminal["events"]]
        self.assertLess(types.index("handoff"), types.index("disclosure"))
        self.assertLess(types.index("reviewer_independent_check_committed"), types.index("disclosure"))
        self.assertIn("reviewer_comparison_validated", types)
        self.assertEqual(terminal["manifest"]["question"], EXAMPLE_QUESTION)
        self.assertIn("final", terminal["manifest"]["outcome"])

        # The paired session remains active while the baseline finishes.
        session_terminal = None
        for _ in range(100):
            session_status, session_snapshot = self.request("GET", f"/api/sessions/{created['session_id']}")
            self.assertEqual(session_status, 200)
            if not session_snapshot["active"]:
                session_terminal = session_snapshot
                break
            time.sleep(0.08)
        self.assertIsNotNone(session_terminal)
        self.assertEqual(session_terminal["baseline"]["manifest"]["condition"], "baseline-interactive")
        self.assertIn("final", session_terminal["baseline"]["manifest"]["outcome"])

        # A refresh is just another read of the same paired recorder state; it
        # cannot create a second paid run or alter reviewer disclosure order.
        refresh_status, refreshed = self.request("GET", f"/api/sessions/{created['session_id']}")
        self.assertEqual(refresh_status, 200)
        self.assertEqual(refreshed["run_id"], run_id)
        self.assertEqual(refreshed["baseline_run_id"], created["baseline_run_id"])
        self.assertEqual(len(list(self.output.iterdir())), 3)

    def test_invalid_dataset_leaves_readable_terminal_failure(self):
        invalid = Path(self.temp.name) / "invalid.csv"
        invalid.write_text("not,a,flights,file\n1,2,3,4\n", encoding="utf-8")
        self.app.csv_path = invalid
        self.app.repo_root = Path(self.temp.name)
        status, created = self.request("POST", "/api/runs", {"question": EXAMPLE_QUESTION})
        self.assertEqual(status, 202)
        for _ in range(80):
            read_status, snapshot = self.request("GET", f"/api/runs/{created['run_id']}")
            if read_status == 404:
                time.sleep(0.05)
                continue
            if not snapshot["active"]:
                break
            time.sleep(0.05)
        self.assertEqual(read_status, 200)
        self.assertEqual(snapshot["manifest"]["status"], "demo_error")
        self.assertIn("error", snapshot["manifest"]["outcome"])

    def test_observed_failed_then_successful_attempts_render_a_candidate(self):
        recorder, outcome = run_retry_fixture(Path(self.temp.name) / "retry-runs")
        events = [json.loads(line) for line in recorder.events_path.read_text(encoding="utf-8").splitlines()]
        observations = [e["payload"] for e in events if e["event_type"] == "tool_observation" and e["payload"].get("tool") == "execute_python"]
        self.assertEqual([item["status"] for item in observations], ["error", "success", "error", "success"])
        self.assertEqual(outcome["status"], "approved")
        self.assertEqual(outcome["terminal_state"], "complete")
        self.assertEqual(outcome["final"]["candidate"]["answer"]["highest_traffic_airport"], "EWR")
        self.assertEqual(outcome["review_status"], "completed")
        html = (Path(__file__).parents[1] / "src" / "data_team" / "static" / "interactive.html").read_text(encoding="utf-8")
        self.assertIn("executionAttemptBlocks", html)
        self.assertIn("reviewIncomplete", html)
        self.assertIn("Technical details", html)
        self.assertIn("Single-agent baseline", html)
        self.assertIn("/api/sessions/", html)

    def test_incomplete_review_keeps_controller_candidate_and_is_not_a_red_failure(self):
        recorder, outcome = run_retry_fixture(Path(self.temp.name) / "incomplete-runs", comparison_matches=False)
        self.assertEqual(outcome["status"], "submitted_without_review")
        self.assertEqual(outcome["review_status"], "incomplete")
        self.assertEqual(outcome["terminal_state"], "complete")
        self.assertEqual(outcome["final"]["candidate"]["answer"]["highest_traffic_airport"], "EWR")
        self.assertIn("review_failure", outcome)
        events = [json.loads(line) for line in recorder.events_path.read_text(encoding="utf-8").splitlines()]
        self.assertIn("review_incomplete", [e["event_type"] for e in events])

    def test_reviewer_prompt_contains_worker_contract_before_python_tool(self):
        transport = OneResponseTransport()
        adapter = AnthropicModelAdapter(transport=transport)
        adapter.next("team.reviewer_before_disclosure", {"role": "reviewer", "question": "public"})
        prompt = json.loads(transport.requests[0]["messages"][0]["content"])
        self.assertIn("worker_instruction", prompt)
        self.assertIn("pandas as pd, json", prompt["worker_instruction"]["input"])

    def test_submission_retry_accepts_execution_from_submission_stage(self):
        repo = Path(__file__).parents[1]
        root = Path(self.temp.name) / "submission-retry-runs"
        question = _interactive_question("How many flights were scheduled from each airport, and how many had a recorded departure?")
        candidate = {"answer": {"rows": [{"airport": "EWR"}]}, "evidence": {"rows": [{"airport": "EWR"}]}}
        executor = DeterministicToolExecutor([
            {"status": "success", "actual_output": json.dumps({"answer": [{"airport": "EWR"}], "evidence": {}}), "execution_id": "invalid-initial"},
            {"status": "success", "actual_output": json.dumps(candidate), "execution_id": "valid-retry"},
            {"status": "success", "actual_output": json.dumps(candidate), "execution_id": "reviewer-valid"},
        ])
        recorder = build_recorder(root, "team-interactive", question, repo / "flights.csv", ResourceLimits())
        controller = SharedController(repo / "flights.csv", question, profile_dataset(repo / "flights.csv"), build_dictionary(load_flights(repo / "flights.csv")), {}, executor, recorder, ResourceLimits())
        outcome = controller.run_team(SubmissionRecoveryAdapter())
        self.assertEqual(outcome["status"], "approved")
        self.assertEqual(outcome["final"]["candidate"], candidate)
        self.assertEqual(outcome["provisional"]["execution_ids"], ["valid-retry"])


if __name__ == "__main__":
    unittest.main()
