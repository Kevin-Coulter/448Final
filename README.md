# CMPSC 448 Final Project

This project studies whether an analyst-programmer-reviewer team produces more accurate, better-supported answers than a single self-checking agent on the same data-science questions. The repository contains the offline benchmark plus a controller-side Anthropic adapter for the two development pilots. The supplied flights CSV is verified and frozen by hash, public benchmark questions and contracts are available, deterministic references and scoring are local, and the shared controller persists run records without exposing private scoring context to a model.

The supplied `flights.csv`, R preparation script, and R documentation remain unchanged. The private key is for controller-side scoring and is never mounted into the worker. Live use is opt-in; the adapter reads `CLAUDE_API_KEY` or `ANTHROPIC_API_KEY` only in the controller process.

## Windows PowerShell setup

From the repository root, the following commands were tested in PowerShell with the available `uv` installation:

```powershell
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -e .
```

The alternative `py -m venv` plus `pip install -e .` path was not tested in this environment. The commands below use the explicit virtual-environment interpreter and do not require activation.

## Offline milestone commands

Verify the local CSV, write `data/manifest.json` and `data/dictionary.json`, and report discrepancies without changing the CSV:

```powershell
.\.venv\Scripts\python.exe -m data_team.cli verify-dataset
```

Regenerate the private reference key from the local CSV and public question file:

```powershell
.\.venv\Scripts\python.exe -m data_team.cli generate-key
```

Run the real-data pipeline checks, evaluator focused cases, independent SQLite checks for Q07/Q11, the hand-checkable fixture, and key reproducibility check:

```powershell
.\.venv\Scripts\python.exe -m data_team.cli run-checks
```

Run the scripted baseline/team workflow, controller correction/error/limit regressions, fixture trace, and attempted actual-CSV demos:

```powershell
.\.venv\Scripts\python.exe -m data_team.cli offline-demo
```

Run records are written under `runs/offline/`. They contain manifests and ordered JSONL events with zero API usage. The demo accepts `--output-root` for a different local record directory.

Build and require the real worker verification for P02. This command returns nonzero if Docker/Podman or the worker image is unavailable, or if either scripted run or worker smoke check fails:

```powershell
docker build -t cmpsc448-worker:offline -f worker\Dockerfile worker
docker image inspect cmpsc448-worker:offline
.\.venv\Scripts\python.exe -m data_team.cli real-worker-demo
```

The implementation uses repository-relative defaults resolved with `pathlib`; each command also accepts explicit `--csv`, `--manifest`, `--dictionary`, `--questions`, or `--key` paths.

Verify the actual Anthropic adapter offline with synthetic Messages/tool-use responses. This makes no network request and needs no API key:

```powershell
.\.venv\Scripts\python.exe -m data_team.cli anthropic-offline-check
```

Proposed one-pair live P01 command (do not run until Docker/Podman is ready and you intend to spend from the persisted `$7.83` pilot allocation):

```powershell
$env:CLAUDE_API_KEY = '<set-in-your-controller-shell-only>'
.\.venv\Scripts\python.exe -m data_team.cli live-pair --question P01 --model claude-haiku-4-5-20251001 --spending runs\spending.json
```

`live-pair` performs worker preflight before the first paid request. A failed preflight returns zero API calls and zero cost. Manifests identify `scripted`, `mocked-provider`, and `live-pilot` workflows with `run_kind`; scored results remain controller-side. The spending ledger also preserves the `$2.00` demo reserve and conservatively accounts for interrupted requests.

## Milestone layout

- `src/data_team/data.py`: reusable pandas loader, byte hash, profile, and dataset checks.
- `src/data_team/dictionary.py`: public field dictionary generated from the supplied documentation and local profile.
- `data/manifest.json` and `data/dictionary.json`: reproducibility artifacts.
- `benchmark/questions.json`: distinct pilot and scored public prompts with required evidence and eligibility rules.
- `benchmark/reference.py`: private deterministic calculations for the two pilots and 12 scored tasks.
- `benchmark/private/reference_answer_key.json`: generated key tied to the CSV SHA-256.
- `benchmark/evaluator.py`: answer/evidence scorer with keyed row matching, tie handling, precision rules, and mismatch details.
- `benchmark/checks.py`: evaluator cases, SQLite cross-checks, and the tiny fixture.
- `src/data_team/tools.py`: shared inspection tool, resource limits, isolation detection, and container-only Python executor.
- `src/data_team/container_worker.py`: restricted worker mounted into a container with only the CSV and generated code.
- `worker/Dockerfile`: reproducible pandas worker image build configuration.
- `src/data_team/controller.py`: shared run recorder and baseline/team controller.
- `src/data_team/scripted.py`: deterministic no-API model adapter and public pilot code requests.
- `src/data_team/offline_demo.py`: fixture correction, approval/unresolved/error/limit regressions, and actual-CSV attempts.

Q11's public answer is the flight-weighted mean arrival delay minus the equally weighted mean of daily means, in minutes. Its required evidence contains the two component means and eligible flight/day counts; the 365 daily aggregates remain private verification detail.

The raw CSV hash, unknown retrieval date/source revision, loader transformations, and any failed or discrepant expected checks are recorded in the manifest rather than inferred or silently corrected.

## Isolation status on this Windows machine

The available environment has WSL 2 but no installed Linux distribution. Docker and Podman are not installed or visible on `PATH`; Docker Desktop and Podman installation paths checked were also absent, and `winget` is unavailable. The smallest machine action is to install Docker Desktop for Windows with its WSL 2 Linux-container backend, approve the administrator prompts, reboot only if the installer requests it, and wait for the engine to become running. The single first verification command is:

```powershell
docker version
```

Then build the worker image and run `real-worker-demo` using the commands above. No backend can be started normally from the current shell. Until that action is completed, the container executor reports `unavailable` and never falls back to host execution.

When available, the worker command applies and records: `--network none`, read-only root filesystem, all capabilities dropped, `no-new-privileges`, PID limit 64, 512 MB memory, one CPU, a restricted tmpfs, and read-only CSV/code/worker mounts. The implementation inspects these requested settings; the smoke checks exercise fresh-dataframe isolation, read-only CSV behavior, output bounds, and timeout cleanup. Network isolation and all resource limits are inspected from the command configuration but are not independently behavior-tested by the current no-backend run.

The fixture trace is intentionally labeled `deterministic-test-stub`; it verifies controller behavior but is not evidence that generated code ran in an isolated worker. A short successful trace is: programmer submits a provisional Q07 candidate with observed count 3; reviewer commits an independent count of 2 before disclosure; reviewer requests an implementation correction; programmer reruns; final evidence reports count 2 and receives full score.
