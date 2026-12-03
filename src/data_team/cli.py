"""Command-line entry points for the offline milestone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .data import load_flights, profile_dataset
from .dictionary import build_dictionary


REPO_ROOT = Path(__file__).resolve().parents[2]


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

    args = parser.parse_args(argv)
    if args.command == "verify-dataset":
        return verify_dataset(Path(args.csv), Path(args.manifest), Path(args.dictionary))
    if args.command == "generate-key":
        return generate_key(Path(args.csv), Path(args.questions), Path(args.key))
    if args.command == "offline-demo":
        return run_offline_demo(Path(args.repo_root), Path(args.output_root))
    if args.command == "real-worker-demo":
        return run_required_real_worker(Path(args.repo_root), Path(args.output_root))
    return run_checks(Path(args.csv), Path(args.questions), Path(args.key))


if __name__ == "__main__":
    raise SystemExit(main())

