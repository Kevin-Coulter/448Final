"""Offline scorer for final answers and supporting evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def load_key(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _key_fields(expected_rows: list[Any], path: str) -> tuple[str, ...]:
    """Infer the required key fields from the frozen evidence table schema."""
    if path.endswith(".daily_rows"):
        return ("date",)
    if path.endswith(".change_rows"):
        return ("origin",)
    if not expected_rows or not isinstance(expected_rows[0], dict):
        return ()
    first = expected_rows[0]
    for fields in (
        ("origin", "quarter"),
        ("origin", "dest"),
        ("departure_recorded", "arrival_delay_recorded"),
        ("origin_count",),
        ("origin",),
        ("carrier",),
        ("hour",),
        ("month",),
        ("date",),
    ):
        if all(field in first for field in fields):
            return fields
    return ()


def _valid_scalar(value: Any) -> bool:
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return False
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return False
    return isinstance(value, (str, int, float, bool))


def _validate_candidate_key(
    row: dict[str, Any],
    key_fields: tuple[str, ...],
    expected_key_types: tuple[type[Any], ...],
    path: str,
    index: int,
    mismatches: list[str],
) -> tuple[Any, ...] | None:
    missing = [field for field in key_fields if field not in row]
    if missing:
        mismatches.append(f"{path}[{index}]: missing required key field(s): {', '.join(missing)}")
        return None
    invalid = []
    for field, expected_type in zip(key_fields, expected_key_types):
        value = row[field]
        if not _valid_scalar(value):
            invalid.append(f"{field} must be a non-null scalar")
        elif type(value) is not expected_type:
            invalid.append(f"{field} must have type {expected_type.__name__}, got {type(value).__name__}")
    if invalid:
        mismatches.append(f"{path}[{index}]: invalid key value ({'; '.join(invalid)})")
        return None
    return tuple(row[field] for field in key_fields)


def _is_float_number(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def _compare(expected: Any, actual: Any, path: str, precision: dict[str, int], mismatches: list[str]) -> None:
    field = path.rsplit(".", 1)[-1]
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            mismatches.append(f"{path}: expected object, got {type(actual).__name__}")
            return
        for key in expected:
            if key not in actual:
                mismatches.append(f"{path}.{key}: missing")
            else:
                _compare(expected[key], actual[key], f"{path}.{key}", precision, mismatches)
        for key in actual:
            if key not in expected:
                mismatches.append(f"{path}.{key}: unexpected field")
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            mismatches.append(f"{path}: expected list, got {type(actual).__name__}")
            return
        expected_list, actual_list = expected, actual
        if field in {"winning_carriers", "winning_hours", "winning_months", "winning_origins", "winning_routes", "destinations"}:
            expected_list = sorted(expected_list, key=lambda x: json.dumps(x, sort_keys=True))
            actual_list = sorted(actual_list, key=lambda x: json.dumps(x, sort_keys=True))
        if len(expected_list) != len(actual_list):
            mismatches.append(f"{path}: expected {len(expected_list)} item(s), got {len(actual_list)}")
            return
        for index, (wanted, received) in enumerate(zip(expected_list, actual_list)):
            _compare(wanted, received, f"{path}[{index}]", precision, mismatches)
        return
    if isinstance(expected, bool) or isinstance(expected, str) or expected is None:
        if expected != actual:
            mismatches.append(f"{path}: expected {expected!r}, got {actual!r}")
        return
    if _is_float_number(expected):
        if not _is_float_number(actual):
            mismatches.append(f"{path}: expected number, got {actual!r}")
        else:
            decimal_places = precision.get(field)
            if decimal_places is None:
                decimal_places = next((value for name, value in precision.items() if f".{name}." in f".{path}."), None)
            if decimal_places is not None:
                tolerance = 0.5 * (10 ** -decimal_places) + 1e-9
                if not math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=tolerance):
                    mismatches.append(f"{path}: expected {expected} (within {tolerance:g}), got {actual}")
            elif expected != actual:
                mismatches.append(f"{path}: expected exact value {expected!r}, got {actual!r}")
        return
    if expected != actual:
        mismatches.append(f"{path}: expected {expected!r}, got {actual!r}")


def _compare_evidence(expected: Any, actual: Any, path: str, precision: dict[str, int], mismatches: list[str]) -> None:
    """Compare evidence recursively while treating keyed row order as irrelevant."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            if key not in actual:
                mismatches.append(f"{path}.{key}: missing")
            elif key in {"rows", "daily_rows", "change_rows"} and isinstance(expected[key], list):
                wanted_rows = expected[key]
                received_rows = actual[key]
                if not isinstance(received_rows, list):
                    mismatches.append(f"{path}.{key}: expected keyed row list")
                    continue
                key_path = f"{path}.{key}"
                key_fields = _key_fields(wanted_rows, key_path)
                if not key_fields:
                    mismatches.append(f"{key_path}: could not determine a required key schema")
                    continue
                expected_key_types = tuple(type(wanted_rows[0][field]) for field in key_fields)
                wanted_map: dict[tuple[Any, ...], dict[str, Any]] = {}
                for index, row in enumerate(wanted_rows):
                    if not isinstance(row, dict):
                        mismatches.append(f"{key_path}.expected[{index}]: expected object")
                        continue
                    row_key = _validate_candidate_key(row, key_fields, expected_key_types, f"{key_path}.expected", index, mismatches)
                    if row_key is not None:
                        wanted_map[row_key] = row
                received_map: dict[tuple[Any, ...], dict[str, Any]] = {}
                duplicate_keys: set[tuple[Any, ...]] = set()
                for index, row in enumerate(received_rows):
                    if not isinstance(row, dict):
                        mismatches.append(f"{key_path}[{index}]: expected object row, got {type(row).__name__}")
                        continue
                    row_key = _validate_candidate_key(row, key_fields, expected_key_types, key_path, index, mismatches)
                    if row_key is None:
                        continue
                    if row_key in received_map:
                        duplicate_keys.add(row_key)
                        mismatches.append(f"{key_path}: duplicate key {row_key!r} at row {index}")
                    else:
                        received_map[row_key] = row
                for row_key in wanted_map:
                    if row_key not in received_map:
                        mismatches.append(f"{key_path}[{row_key!r}]: missing row")
                    else:
                        _compare(wanted_map[row_key], received_map[row_key], f"{key_path}[{row_key!r}]", precision, mismatches)
                for row_key in received_map:
                    if row_key not in wanted_map:
                        mismatches.append(f"{key_path}[{row_key!r}]: unexpected row")
            else:
                _compare_evidence(expected[key], actual[key], f"{path}.{key}", precision, mismatches)
        for key in actual:
            if key not in expected:
                mismatches.append(f"{path}.{key}: unexpected field")
        return
    if isinstance(expected, list):
        _compare(expected, actual, path, precision, mismatches)
        return
    _compare(expected, actual, path, precision, mismatches)


def score_response(question_id: str, response: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    """Score answer and evidence independently and return mismatch details."""
    records = {**key.get("pilots", {}), **key.get("scored", {})}
    if question_id not in records:
        raise KeyError(f"Unknown question id {question_id!r}")
    expected = records[question_id]
    answer_mismatches: list[str] = []
    evidence_mismatches: list[str] = []
    precision = expected.get("precision", {})
    candidate = response if isinstance(response, dict) else {}
    _compare(expected["answer"], candidate.get("answer"), "answer", precision, answer_mismatches)
    if "evidence" not in candidate:
        evidence_mismatches.append("evidence: missing required evidence")
    else:
        _compare_evidence(expected["evidence"], candidate["evidence"], "evidence", precision, evidence_mismatches)
    return {
        "question_id": question_id,
        "answer_correct": not answer_mismatches,
        "evidence_correct": not evidence_mismatches,
        "answer_mismatches": answer_mismatches,
        "evidence_mismatches": evidence_mismatches,
        "fully_correct": not answer_mismatches and not evidence_mismatches,
    }

