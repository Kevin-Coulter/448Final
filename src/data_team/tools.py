"""Shared controller-side inspection and container-backed Python tools.

Generated code is never executed on the host. When Docker or Podman is not
available, execute() returns an explicit ``unavailable`` result.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .data import deterministic_sample, load_flights, sha256_file


TOOL_DOCUMENTATION = {
    "inspect_dataset": {
        "purpose": "Inspect schema, missing counts, bounded samples, or a column summary.",
        "input": "operation plus optional columns and sample row count",
        "output": "JSON-safe profile information; no private reference values",
    },
    "execute_python": {
        "purpose": "Run a complete pandas snippet against a fresh analytical dataframe.",
        "input": "Python source code; the worker already provides pandas as pd, json, and the analytical dataframe as df.",
        "output": "execution_id, status, bounded stdout, errors, and duration. A successful structured candidate can be submitted later by returning that execution_id at a submit stage.",
        "constraints": "Container only; no imports, open(), network, credentials, repository, private key, or prior run mounts. The CSV is already loaded into df; do not reload it. Use print(json.dumps({...})) for compact structured output.",
        "example": "print(json.dumps({'row_count': int(len(df)), 'first_columns': list(df.columns[:3])}))",
        "submission": "At submit stages, return {\"execution_id\": \"...\"} for a successful current-attempt execution whose stdout is the complete {\"answer\": {...}, \"evidence\": {...}} object. The controller validates the public response contract and scores it privately.",
    },
}
DEFAULT_WORKER_IMAGE = "cmpsc448-worker:offline"


def resolve_container_executable(name: str) -> str | None:
    """Resolve a container CLI, preferring PATH and then local Docker Desktop."""
    found = shutil.which(name)
    if found:
        return str(Path(found).resolve())
    if os.name == "nt" and name == "docker":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            fallback = Path(local_app_data) / "Programs" / "DockerDesktop" / "resources" / "bin" / "docker.exe"
            if fallback.is_file():
                return str(fallback.resolve())
    return None


@dataclass(frozen=True)
class ResourceLimits:
    timeout_seconds: float = 10.0
    preflight_timeout_seconds: float = 30.0
    memory_mb: int = 512
    output_chars: int = 12_000
    max_python_calls: int = 10
    max_correction_cycles: int = 1


@dataclass
class ToolResult:
    tool: str
    request_id: str
    status: str
    actual_output: Any
    errors: str | None
    duration_ms: int
    execution_id: str | None = None
    exit_status: int | None = None
    isolation_backend: str | None = None
    isolation_verified: bool = False
    isolation_settings: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def inspect_dataset(csv_path: str | Path, operation: str = "profile", columns: list[str] | None = None, sample_rows: int = 5) -> ToolResult:
    """Run the shared read-only inspection tool in the controller."""
    started = time.perf_counter()
    request_id = f"inspect-{uuid.uuid4().hex}"
    try:
        frame = load_flights(csv_path)
        if operation == "profile":
            output = {
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()},
                "missing_counts": {name: int(frame[name].isna().sum()) for name in frame.columns},
                "sample": deterministic_sample(frame, min(max(sample_rows, 0), 20)),
            }
        elif operation == "column_summary":
            requested = columns or list(frame.columns)
            unknown = sorted(set(requested) - set(frame.columns))
            if unknown:
                raise ValueError(f"unknown columns: {unknown}")
            output = {
                name: {
                    "dtype": str(frame[name].dtype),
                    "missing_count": int(frame[name].isna().sum()),
                    "non_missing_count": int(frame[name].notna().sum()),
                }
                for name in requested
            }
        elif operation == "sample":
            output = {"sample": deterministic_sample(frame, min(max(sample_rows, 0), 20))}
        else:
            raise ValueError(f"unsupported inspection operation: {operation!r}")
        return ToolResult("inspect_dataset", request_id, "success", output, None, int((time.perf_counter() - started) * 1000))
    except Exception as exc:  # controller-facing tool contract
        return ToolResult("inspect_dataset", request_id, "error", None, f"{type(exc).__name__}: {exc}", int((time.perf_counter() - started) * 1000))


def detect_isolation_backend(image: str = DEFAULT_WORKER_IMAGE) -> dict[str, Any]:
    """Detect a usable local container CLI without downloading or running code."""
    candidates = []
    for name in ("docker", "podman"):
        executable = resolve_container_executable(name)
        if executable:
            candidates.append({"name": name, "executable": executable})
    if not candidates:
        return {
            "available": False,
            "backend": None,
            "image": image,
            "reason": "Neither Docker nor Podman is installed or visible on PATH.",
            "checked": ["docker", "podman"],
        }
    failures = []
    for candidate in candidates:
        try:
            probe = subprocess.run([candidate["executable"], "info"], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            failures.append(f"{candidate['name']} daemon probe timed out")
            continue
        except OSError as exc:
            failures.append(f"{candidate['name']} could not be started: {exc}")
            continue
        if probe.returncode == 0:
            try:
                image_probe = subprocess.run([candidate["executable"], "image", "inspect", image], capture_output=True, text=True, timeout=5)
            except subprocess.TimeoutExpired:
                failures.append(f"{candidate['name']} image probe timed out")
                continue
            if image_probe.returncode == 0:
                return {"available": True, "backend": candidate["name"], "executable": candidate["executable"], "image": image, "reason": None}
            failures.append(f"{candidate['name']} is running but image {image!r} is not present locally")
        else:
            failures.append(f"{candidate['name']} daemon probe failed: {probe.stderr.strip()[:300]}")
    return {"available": False, "backend": None, "image": image, "reason": "; ".join(failures), "checked": [item["name"] for item in candidates]}


class IsolatedPythonExecutor:
    """Execute generated code only in a pre-existing local container image."""

    def __init__(self, csv_path: str | Path, limits: ResourceLimits | None = None, image: str = DEFAULT_WORKER_IMAGE) -> None:
        self.csv_path = Path(csv_path).resolve()
        self.limits = limits or ResourceLimits()
        self.backend = detect_isolation_backend(image)
        self.isolation_settings = {
            "network": "none",
            "root_filesystem": "read_only",
            "capabilities": "all_dropped",
            "no_new_privileges": True,
            "pids_limit": 64,
            "memory_mb": self.limits.memory_mb,
            "cpus": 1,
            "tmpfs": "/tmp:rw,noexec,nosuid,size=64m",
            "csv_mount": "read_only",
            "private_key_mount": False,
            "repository_mount": False,
            "credentials_mount": False,
        }

    def execute(self, code: str, *, timeout_seconds: float | None = None) -> ToolResult:
        started = time.perf_counter()
        request_id = f"python-{uuid.uuid4().hex}"
        execution_id = f"exec-{uuid.uuid4().hex}"
        if not self.backend["available"]:
            return ToolResult(
                "execute_python", request_id, "unavailable", None, self.backend["reason"],
                int((time.perf_counter() - started) * 1000), execution_id=execution_id,
                isolation_backend=None, isolation_verified=False,
                isolation_settings=self.isolation_settings,
            )
        backend = self.backend["backend"]
        executable = self.backend["executable"]
        execution_timeout = self.limits.timeout_seconds if timeout_seconds is None else timeout_seconds
        with tempfile.TemporaryDirectory(prefix="cmpsc448-worker-") as temp_dir:
            temp = Path(temp_dir)
            code_path = temp / "code.py"
            code_path.write_text(code, encoding="utf-8", newline="\n")
            worker_path = Path(__file__).with_name("container_worker.py").resolve()
            command = [
                executable, "run", "--rm", "-i", "--network", "none", "--read-only",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--label", "cmpsc448.offline=true", "--pids-limit", "64", "--memory", f"{self.limits.memory_mb}m", "--cpus", "1",
                "--name", execution_id,
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--mount", f"type=bind,source={self.csv_path},target=/workspace/data/flights.csv,readonly",
                "--mount", f"type=bind,source={code_path},target=/workspace/code.py,readonly",
                "--mount", f"type=bind,source={worker_path},target=/workspace/container_worker.py,readonly",
                self.backend["image"], "python", "/workspace/container_worker.py",
            ]
            try:
                completed = subprocess.run(command, input="{}", capture_output=True, text=True, encoding="utf-8", timeout=execution_timeout)
            except subprocess.TimeoutExpired as exc:
                cleanup = subprocess.run([executable, "rm", "-f", execution_id], capture_output=True, text=True, timeout=5)
                cleanup_verified = cleanup.returncode == 0 or "No such container" in cleanup.stderr
                return ToolResult("execute_python", request_id, "timeout", {"cleanup_verified": cleanup_verified}, f"worker timed out after {execution_timeout}s", int((time.perf_counter() - started) * 1000), execution_id=execution_id, isolation_backend=backend, isolation_verified=True, isolation_settings={**self.isolation_settings, "timeout_cleanup_verified": cleanup_verified})
            if completed.returncode != 0:
                errors = completed.stderr[-self.limits.output_chars:] or f"container exit {completed.returncode}"
                if "__import__" in errors:
                    errors += " Worker note: pd, json, and df are already provided; do not import modules."
                return ToolResult("execute_python", request_id, "error", completed.stdout[-self.limits.output_chars:], errors, int((time.perf_counter() - started) * 1000), execution_id=execution_id, exit_status=completed.returncode, isolation_backend=backend, isolation_verified=True, isolation_settings=self.isolation_settings)
            try:
                payload = json.loads(completed.stdout)
            except json.JSONDecodeError:
                return ToolResult("execute_python", request_id, "error", completed.stdout[-self.limits.output_chars:], "worker returned invalid JSON", int((time.perf_counter() - started) * 1000), execution_id=execution_id, exit_status=completed.returncode, isolation_backend=backend, isolation_verified=True, isolation_settings=self.isolation_settings)
            errors = payload.get("errors")
            if isinstance(errors, str) and "__import__" in errors:
                errors += " Worker note: pd, json, and df are already provided; do not import modules."
            return ToolResult(
                "execute_python", request_id, payload.get("status", "error"), payload.get("stdout", "")[:self.limits.output_chars],
                errors, int((time.perf_counter() - started) * 1000), execution_id=execution_id,
                exit_status=completed.returncode, isolation_backend=backend, isolation_verified=True, isolation_settings=self.isolation_settings,
            )


def run_worker_preflight(executor: IsolatedPythonExecutor, *, expected_data_sha256: str, expected_row_count: int, attempts: int = 2) -> dict[str, Any]:
    """Verify the local dataset and run bounded readiness probes without model transport."""
    started = time.perf_counter()
    actual_data_sha256 = sha256_file(executor.csv_path)
    hash_verified = actual_data_sha256 == expected_data_sha256
    result: dict[str, Any] = {
        "passed": False,
        "api_calls": 0,
        "backend": executor.backend,
        "hash_verified": hash_verified,
        "expected_data_sha256": expected_data_sha256,
        "actual_data_sha256": actual_data_sha256,
        "probes": [],
    }
    if not executor.backend.get("available"):
        result["reason"] = executor.backend.get("reason", "worker unavailable")
        result["preflight_duration_ms"] = int((time.perf_counter() - started) * 1000)
        return result
    if not hash_verified:
        result["reason"] = "dataset hash mismatch"
        result["preflight_duration_ms"] = int((time.perf_counter() - started) * 1000)
        return result
    probe_code = "print(json.dumps({'pandas_ok': bool(df['dest'].notna().any()), 'row_count': int(len(df))}))"
    for index in range(attempts):
        probe_started = time.perf_counter()
        probe = executor.execute(probe_code, timeout_seconds=executor.limits.preflight_timeout_seconds)
        parsed: dict[str, Any] | None = None
        if probe.status == "success":
            try:
                parsed = json.loads(str(probe.actual_output).strip())
            except json.JSONDecodeError:
                parsed = None
        probe_passed = parsed == {"pandas_ok": True, "row_count": expected_row_count}
        result["probes"].append({
            "attempt": index + 1,
            "passed": probe_passed,
            "duration_ms": int((time.perf_counter() - probe_started) * 1000),
            "result": probe.as_dict(),
            "observed": parsed,
        })
    result["passed"] = hash_verified and len(result["probes"]) == attempts and all(item["passed"] for item in result["probes"])
    if not result["passed"]:
        result["reason"] = "one or more readiness probes failed"
    result["preflight_duration_ms"] = int((time.perf_counter() - started) * 1000)
    return result


class DeterministicToolExecutor:
    """Test-only executor for controller routing; never represents isolation."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = list(results)
        self.calls: list[str] = []

    def execute(self, code: str) -> ToolResult:
        self.calls.append(code)
        payload = self.results.pop(0) if self.results else {"status": "error", "errors": "no scripted execution result"}
        return ToolResult(
            "execute_python", f"scripted-{uuid.uuid4().hex}", payload.get("status", "success"), payload.get("actual_output"),
            payload.get("errors"), int(payload.get("duration_ms", 1)), execution_id=payload.get("execution_id", f"exec-scripted-{uuid.uuid4().hex}"),
            exit_status=payload.get("exit_status", 0), isolation_backend="deterministic-test-stub", isolation_verified=False, isolation_settings={"test_stub": True},
        )

