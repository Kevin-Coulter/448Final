"""Focused offline checks for the evaluator and the two difficult questions."""

from __future__ import annotations

import copy
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from benchmark.evaluator import load_key, score_response
from benchmark.reference import generate_reference_key
from data_team.data import load_flights, sha256_file


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _close(a: float, b: float, tolerance: float = 1e-9) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance)


def _evidence_field_paths(value: Any, prefix: str = "") -> set[str]:
    """Flatten the private evidence shape into the public contract paths."""
    if isinstance(value, dict):
        paths: set[str] = set()
        for field, child in value.items():
            child_prefix = f"{prefix}.{field}" if prefix else field
            paths.update(_evidence_field_paths(child, child_prefix))
        return paths
    if isinstance(value, list):
        if value and all(isinstance(row, dict) for row in value):
            paths: set[str] = set()
            for field in value[0]:
                paths.add(f"{prefix}.{field}")
            return paths
        return {prefix}
    return {prefix}


def _audit_public_contracts(question_path: str | Path, key: dict[str, Any]) -> dict[str, Any]:
    public = json.loads(Path(question_path).read_text(encoding="utf-8"))
    questions = [*public["pilots"], *public["scored"]]
    records = {**key["pilots"], **key["scored"]}
    discrepancies: list[str] = []
    checked: list[dict[str, Any]] = []
    for question in questions:
        question_id = question.get("id")
        record = records.get(question_id)
        contract = question.get("output_contract")
        if record is None:
            discrepancies.append(f"{question_id}: public question has no private scoring record")
            continue
        if not question.get("prompt") or not question.get("required_evidence") or not question.get("public_definitions"):
            discrepancies.append(f"{question_id}: missing public prompt, evidence requirement, or definitions")
        if not isinstance(contract, dict):
            discrepancies.append(f"{question_id}: missing structured public output contract")
            continue
        expected_answer_fields = set(record["answer"])
        public_answer_fields = set(contract.get("answer_fields", []))
        if expected_answer_fields != public_answer_fields:
            discrepancies.append(f"{question_id}: answer fields differ (private={sorted(expected_answer_fields)!r}, public={sorted(public_answer_fields)!r})")
        expected_evidence_fields = _evidence_field_paths(record["evidence"])
        public_evidence_fields = set(contract.get("evidence_fields", []))
        if expected_evidence_fields != public_evidence_fields:
            discrepancies.append(f"{question_id}: evidence fields differ (private={sorted(expected_evidence_fields)!r}, public={sorted(public_evidence_fields)!r})")
        unit_fields = set(contract.get("units", {}))
        contract_fields = public_answer_fields | public_evidence_fields
        missing_units = sorted(contract_fields - unit_fields)
        if missing_units:
            discrepancies.append(f"{question_id}: missing units for {missing_units!r}")
        if not contract.get("precision"):
            discrepancies.append(f"{question_id}: missing precision contract")
        if any(value == 2 for value in record.get("precision", {}).values()):
            precision_text = json.dumps(contract.get("precision", {})).lower()
            if "two decimal" not in precision_text and "two decimal" not in question["prompt"].lower():
                discrepancies.append(f"{question_id}: two-decimal private fields are not disclosed publicly")
        checked.append({"id": question_id, "answer_fields": sorted(public_answer_fields), "evidence_fields": sorted(public_evidence_fields), "status": "passed"})
    expected_ids = set(records)
    public_ids = {question.get("id") for question in questions}
    if expected_ids != public_ids:
        discrepancies.append(f"question ID set differs (private={sorted(expected_ids)!r}, public={sorted(public_ids)!r})")
    return {"status": "passed" if not discrepancies else "failed", "question_count": len(questions), "checked": checked, "discrepancies": discrepancies}


def _sqlite_connection(frame: pd.DataFrame) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE flights (origin TEXT, arr_delay REAL, scheduled_date TEXT)")
    rows = []
    for row in frame.itertuples(index=False):
        date = None
        if all(pd.notna(getattr(row, field)) for field in ("year", "month", "day")):
            date = f"{int(row.year):04d}-{int(row.month):02d}-{int(row.day):02d}"
        rows.append((row.origin if pd.notna(row.origin) else None, row.arr_delay if pd.notna(row.arr_delay) else None, date))
    connection.executemany("INSERT INTO flights(origin, arr_delay, scheduled_date) VALUES (?, ?, ?)", rows)
    connection.commit()
    return connection


def _verify_q07_sql(frame: pd.DataFrame, key: dict[str, Any]) -> None:
    connection = _sqlite_connection(frame)
    sql_rows = connection.execute(
        """
        SELECT origin,
               SUM(CASE WHEN arr_delay >= 15 THEN 1 ELSE 0 END) AS late_count,
               COUNT(arr_delay) AS observed_count
        FROM flights
        WHERE origin IN ('EWR', 'JFK', 'LGA')
        GROUP BY origin
        ORDER BY origin
        """
    ).fetchall()
    reference_rows = {row["origin"]: row for row in key["scored"]["Q07"]["evidence"]["rows"]}
    for origin, late_count, observed_count in sql_rows:
        expected = reference_rows[origin]
        _assert((late_count, observed_count) == (expected["late_count"], expected["observed_count"]), f"Q07 SQL mismatch for {origin}")
        _assert(_close(100.0 * late_count / observed_count, expected["percentage"]), f"Q07 SQL rate mismatch for {origin}")
    _assert(sum(row[2] for row in sql_rows) == int(frame["arr_delay"].notna().sum()), "Q07 airport denominators do not sum to global observed count")
    connection.close()


def _verify_q11_sql(frame: pd.DataFrame, key: dict[str, Any]) -> None:
    connection = _sqlite_connection(frame)
    flight_mean, flight_count, day_count = connection.execute(
        """
        SELECT AVG(arr_delay), COUNT(arr_delay), COUNT(DISTINCT scheduled_date)
        FROM flights
        WHERE origin = 'EWR' AND arr_delay IS NOT NULL AND scheduled_date IS NOT NULL
        """
    ).fetchone()
    daily_rows = connection.execute(
        """
        SELECT scheduled_date, AVG(arr_delay), COUNT(arr_delay)
        FROM flights
        WHERE origin = 'EWR' AND arr_delay IS NOT NULL AND scheduled_date IS NOT NULL
        GROUP BY scheduled_date
        ORDER BY scheduled_date
        """
    ).fetchall()
    day_mean = sum(row[1] for row in daily_rows) / len(daily_rows)
    expected_answer = key["scored"]["Q11"]["answer"]
    expected_evidence = key["scored"]["Q11"]["evidence"]["summary"]
    _assert(_close(flight_mean, expected_evidence["flight_weighted_mean_minutes"]), "Q11 SQLite flight-weighted mean mismatch")
    _assert(_close(day_mean, expected_evidence["day_weighted_mean_minutes"]), "Q11 SQLite day-weighted mean mismatch")
    _assert((flight_count, day_count) == (expected_evidence["eligible_flights"], expected_evidence["eligible_days"]), "Q11 SQLite eligibility mismatch")
    _assert(_close(flight_mean - day_mean, expected_answer["difference_minutes"]), "Q11 SQLite difference mismatch")
    connection.close()


def _verify_fixture() -> None:
    """Hand-check the threshold, missing denominator, and daily weighting."""
    fixture = pd.DataFrame(
        [
            {"origin": "EWR", "arr_delay": 15.0, "dep_delay": 15.0, "date": "2013-01-01"},
            {"origin": "EWR", "arr_delay": None, "dep_delay": 15.0, "date": "2013-01-01"},
            {"origin": "EWR", "arr_delay": 0.0, "dep_delay": 0.0, "date": "2013-01-02"},
            {"origin": "EWR", "arr_delay": 0.0, "dep_delay": 0.0, "date": "2013-01-02"},
            {"origin": "EWR", "arr_delay": 0.0, "dep_delay": 0.0, "date": "2013-01-02"},
        ]
    )
    observed = fixture["arr_delay"].dropna()
    _assert(int(observed.ge(15).sum()) == 1, "Q07 15-minute equality boundary failed")
    _assert(len(observed) == 4, "Q07 missing-delay denominator failed")
    flight_mean = float(observed.mean())
    day_mean = float(fixture.dropna(subset=["arr_delay"]).groupby("date")["arr_delay"].mean().mean())
    _assert(_close(flight_mean, 3.75), "Fixture flight-weighted mean failed")
    _assert(_close(day_mean, 7.5), "Fixture equally weighted daily mean failed")
    _assert(_close(flight_mean - day_mean, -3.75), "Fixture weighting difference failed")


def _verify_q03_exact_numeric() -> dict[str, Any]:
    """Q03 distance fields use exact numeric comparison, not 0-decimal rounding."""
    key = {
        "pilots": {},
        "scored": {
            "Q03": {
                "answer": {"maximum_distance_miles": 100},
                "evidence": {"rows": [{"origin": "AAA", "dest": "BBB", "distance_miles": 100}], "eligible_count": 1},
                "precision": {},
            }
        },
    }
    exact = {"answer": {"maximum_distance_miles": 100.0}, "evidence": {"rows": [{"origin": "AAA", "dest": "BBB", "distance_miles": 100.0}], "eligible_count": 1}}
    answer_result = score_response("Q03", exact, key)
    _assert(answer_result["answer_correct"] and answer_result["evidence_correct"], f"Q03 100.0 exact numeric check failed: {answer_result}")

    wrong_answer = copy.deepcopy(exact)
    wrong_answer["answer"]["maximum_distance_miles"] = 100.4
    wrong_answer_result = score_response("Q03", wrong_answer, key)
    _assert(not wrong_answer_result["answer_correct"] and wrong_answer_result["evidence_correct"], "Q03 answer exact numeric mismatch was not isolated")

    wrong_evidence = copy.deepcopy(exact)
    wrong_evidence["evidence"]["rows"][0]["distance_miles"] = 100.4
    wrong_evidence_result = score_response("Q03", wrong_evidence, key)
    _assert(wrong_evidence_result["answer_correct"] and not wrong_evidence_result["evidence_correct"], "Q03 evidence exact numeric mismatch was not isolated")
    return {"exact_100_float": answer_result, "wrong_answer_100_4": wrong_answer_result, "wrong_evidence_100_4": wrong_evidence_result}


def _verify_evaluator(key: dict[str, Any]) -> dict[str, Any]:
    q04 = key["scored"]["Q04"]
    correct = {"answer": copy.deepcopy(q04["answer"]), "evidence": copy.deepcopy(q04["evidence"])}
    correct_result = score_response("Q04", correct, key)
    _assert(correct_result["fully_correct"], f"Correct response failed: {correct_result}")

    reordered = {"answer": copy.deepcopy(key["scored"]["Q07"]["answer"]), "evidence": copy.deepcopy(key["scored"]["Q07"]["evidence"])}
    reordered["evidence"]["rows"].reverse()
    reordered_result = score_response("Q07", reordered, key)
    _assert(reordered_result["fully_correct"], f"Reordered evidence failed: {reordered_result}")

    rounded = copy.deepcopy(reordered)
    rounded["answer"]["rate_by_origin"] = {origin: round(rate, 2) for origin, rate in rounded["answer"]["rate_by_origin"].items()}
    for row in rounded["evidence"]["rows"]:
        row["percentage"] = round(row["percentage"], 2)
    rounded_result = score_response("Q07", rounded, key)
    _assert(rounded_result["fully_correct"], f"Two-decimal precision check failed: {rounded_result}")

    wrong_denominator = copy.deepcopy(reordered)
    wrong_denominator["evidence"]["rows"][0]["observed_count"] += 1
    wrong_denominator_result = score_response("Q07", wrong_denominator, key)
    _assert(wrong_denominator_result["answer_correct"] and not wrong_denominator_result["evidence_correct"], "Wrong denominator did not isolate evidence failure")

    duplicate_base = copy.deepcopy(key["scored"]["Q07"]["evidence"]["rows"])
    duplicate_first = {"answer": copy.deepcopy(key["scored"]["Q07"]["answer"]), "evidence": {"rows": [duplicate_base[0], duplicate_base[0], duplicate_base[1], duplicate_base[2]]}}
    duplicate_last = {"answer": copy.deepcopy(key["scored"]["Q07"]["answer"]), "evidence": {"rows": [duplicate_base[1], duplicate_base[2], duplicate_base[0], duplicate_base[0]]}}
    duplicate_first_result = score_response("Q07", duplicate_first, key)
    duplicate_last_result = score_response("Q07", duplicate_last, key)
    _assert(duplicate_first_result["answer_correct"] and not duplicate_first_result["evidence_correct"], "Duplicate-first evidence was not rejected")
    _assert(duplicate_last_result["answer_correct"] and not duplicate_last_result["evidence_correct"], "Duplicate-last evidence was not rejected")
    _assert(any("duplicate key" in mismatch for mismatch in duplicate_first_result["evidence_mismatches"]), "Duplicate-first mismatch was not useful")
    _assert(any("duplicate key" in mismatch for mismatch in duplicate_last_result["evidence_mismatches"]), "Duplicate-last mismatch was not useful")

    null_row = {"answer": copy.deepcopy(key["scored"]["Q07"]["answer"]), "evidence": {"rows": [None, *copy.deepcopy(duplicate_base)]}}
    null_row_result = score_response("Q07", null_row, key)
    _assert(null_row_result["answer_correct"] and not null_row_result["evidence_correct"], "Null evidence row was not rejected")

    invalid_key_type = {"answer": copy.deepcopy(key["scored"]["Q10"]["answer"]), "evidence": copy.deepcopy(key["scored"]["Q10"]["evidence"])}
    invalid_key_type["evidence"]["rows"][0]["hour"] = "0"
    invalid_key_type_result = score_response("Q10", invalid_key_type, key)
    _assert(invalid_key_type_result["answer_correct"] and not invalid_key_type_result["evidence_correct"], "Invalid key type was not rejected")

    q11_correct = {"answer": copy.deepcopy(key["scored"]["Q11"]["answer"]), "evidence": copy.deepcopy(key["scored"]["Q11"]["evidence"])}
    q11_incorrect_count = copy.deepcopy(q11_correct)
    q11_incorrect_count["evidence"]["summary"]["eligible_days"] += 1
    q11_incorrect_count_result = score_response("Q11", q11_incorrect_count, key)
    _assert(q11_incorrect_count_result["answer_correct"] and not q11_incorrect_count_result["evidence_correct"], "Q11 incorrect supporting count was not isolated")

    missing = {"answer": copy.deepcopy(key["scored"]["Q01"]["answer"])}
    missing_result = score_response("Q01", missing, key)
    _assert(missing_result["answer_correct"] and not missing_result["evidence_correct"], "Missing evidence received credit")

    tie_key = {"scored": {"TIE": {"answer": {"winning_carriers": ["AA", "UA"], "max": 5}, "evidence": {"rows": [{"carrier": "AA", "count": 5}, {"carrier": "UA", "count": 5}]}, "precision": {}}}}
    tie_response = {"answer": {"winning_carriers": ["UA", "AA"], "max": 5}, "evidence": {"rows": [{"carrier": "UA", "count": 5}, {"carrier": "AA", "count": 5}]}}
    tie_result = score_response("TIE", tie_response, tie_key)
    _assert(tie_result["fully_correct"], f"Tie/reordering check failed: {tie_result}")
    return {"correct": correct_result, "reordered_evidence": reordered_result, "rounded_rates": rounded_result, "wrong_denominator": wrong_denominator_result, "duplicate_first": duplicate_first_result, "duplicate_last": duplicate_last_result, "null_row": null_row_result, "invalid_key_type": invalid_key_type_result, "q11_incorrect_supporting_count": q11_incorrect_count_result, "missing_evidence": missing_result, "ties": tie_result}


def run_all_checks(csv_path: str | Path, question_path: str | Path, key_path: str | Path) -> dict[str, Any]:
    frame = load_flights(csv_path)
    key = load_key(key_path)
    generated = generate_reference_key(csv_path, question_path)
    _assert(generated == key, "Stored answer key differs from a fresh calculation")
    contract_audit = _audit_public_contracts(question_path, key)
    _assert(contract_audit["status"] == "passed", f"Public/private contract audit failed: {contract_audit}")
    _verify_q07_sql(frame, key)
    _verify_q11_sql(frame, key)
    _verify_fixture()
    q03_exact_numeric = _verify_q03_exact_numeric()
    evaluator_results = _verify_evaluator(key)
    return {
        "status": "passed",
        "data_sha256": sha256_file(csv_path),
        "reference_reproduced": True,
        "public_contract_audit": contract_audit,
        "sql_cross_checks": {"Q07": "passed", "Q11": "passed"},
        "fixture_checks": "passed",
        "q03_exact_numeric_check": q03_exact_numeric,
        "evaluator_checks": evaluator_results,
    }

