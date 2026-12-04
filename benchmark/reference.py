"""Deterministic offline calculations for the pilots and scored benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_team.data import EXPECTED_ORIGINS, sha256_file


def _int(value: Any) -> int:
    return int(value)


def _float(value: Any) -> float:
    return float(value)


def _question_map(question_path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(question_path.read_text(encoding="utf-8"))
    return {item["id"]: item for group in ("pilots", "scored") for item in payload[group]}


def _pilot_answers(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    destinations = sorted(frame["dest"].dropna().astype(str).unique().tolist())
    speed_eligible = frame["distance"].notna() & frame["air_time"].notna() & frame["air_time"].gt(0)
    speeds = frame.loc[speed_eligible, "distance"] * 60.0 / frame.loc[speed_eligible, "air_time"]
    return {
        "P01": {
            "answer": {"distinct_count": len(destinations)},
            "evidence": {"destinations": destinations},
            "precision": {},
        },
        "P02": {
            "answer": {"eligible_count": int(len(speeds)), "median_mph": _float(speeds.median())},
            "evidence": {"eligible_count": int(len(speeds)), "median_mph": _float(speeds.median())},
            "precision": {"median_mph": 2},
        },
    }


def _scored_answers(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    answers: dict[str, dict[str, Any]] = {}

    by_origin = frame.groupby("origin", sort=True).size()
    answers["Q01"] = {
        "answer": {"counts_by_origin": {origin: _int(by_origin[origin]) for origin in EXPECTED_ORIGINS}, "total_count": _int(len(frame))},
        "evidence": {"rows": [{"origin": origin, "count": _int(by_origin[origin])} for origin in EXPECTED_ORIGINS], "total_count": _int(len(frame))},
        "precision": {},
    }

    monthly = frame.groupby("month", sort=True).size()
    max_month_count = int(monthly.max())
    answers["Q02"] = {
        "answer": {"winning_months": [int(month) for month in monthly[monthly == max_month_count].index], "max_count": max_month_count},
        "evidence": {"rows": [{"month": int(month), "count": _int(monthly.get(month, 0))} for month in range(1, 13)]},
        "precision": {},
    }

    route_eligible = frame.dropna(subset=["origin", "dest", "distance"])
    maximum_distance = float(route_eligible["distance"].max())
    route_rows = route_eligible.loc[route_eligible["distance"].eq(maximum_distance), ["origin", "dest", "distance"]].drop_duplicates()
    route_rows = route_rows.sort_values(["origin", "dest"], kind="stable")
    routes = [{"origin": str(row.origin), "dest": str(row.dest)} for row in route_rows.itertuples()]
    answers["Q03"] = {
        "answer": {"maximum_distance_miles": maximum_distance, "winning_routes": routes, "eligible_count": int(len(route_eligible))},
        "evidence": {"rows": [{"origin": str(row.origin), "dest": str(row.dest), "distance_miles": _float(row.distance)} for row in route_rows.itertuples()], "eligible_count": int(len(route_eligible))},
        "precision": {},
    }

    jfk = frame.loc[frame["origin"].eq("JFK")].dropna(subset=["carrier", "dest"])
    destination_counts = jfk.groupby("carrier")["dest"].nunique().sort_index()
    max_destinations = int(destination_counts.max())
    answers["Q04"] = {
        "answer": {"winning_carriers": [str(x) for x in destination_counts[destination_counts == max_destinations].index], "max_distinct_destinations": max_destinations},
        "evidence": {"rows": [{"carrier": str(carrier), "distinct_destinations": _int(count)} for carrier, count in destination_counts.items()]},
        "precision": {},
    }

    tail_eligible = frame.dropna(subset=["tailnum", "origin"])
    origins_per_tail = tail_eligible.groupby("tailnum")["origin"].nunique()
    aircraft_counts = origins_per_tail.value_counts().to_dict()
    answers["Q05"] = {
        "answer": {"aircraft_at_all_three_origins": int(aircraft_counts.get(3, 0))},
        "evidence": {"rows": [{"origin_count": count, "distinct_aircraft_count": int(aircraft_counts.get(count, 0))} for count in (1, 2, 3)]},
        "precision": {},
    }

    observed_arrival = frame.dropna(subset=["carrier", "arr_delay"])
    carrier_stats = observed_arrival.groupby("carrier")["arr_delay"].agg(observation_count="count", mean_minutes="mean")
    eligible_carriers = carrier_stats.loc[carrier_stats["observation_count"] >= 1000].sort_index()
    lowest_mean = float(eligible_carriers["mean_minutes"].min())
    answers["Q06"] = {
        "answer": {"winning_carriers": [str(x) for x in eligible_carriers[eligible_carriers["mean_minutes"].eq(lowest_mean)].index], "lowest_mean_minutes": lowest_mean},
        "evidence": {"rows": [{"carrier": str(carrier), "observation_count": _int(row.observation_count), "mean_minutes": _float(row.mean_minutes)} for carrier, row in eligible_carriers.iterrows()]},
        "precision": {"lowest_mean_minutes": 2, "mean_minutes": 2},
    }

    q07_rows = []
    for origin in EXPECTED_ORIGINS:
        values = frame.loc[frame["origin"].eq(origin), "arr_delay"].dropna()
        observed = int(len(values))
        late = int(values.ge(15).sum())
        q07_rows.append({"origin": origin, "late_count": late, "observed_count": observed, "percentage": _float(100.0 * late / observed)})
    answers["Q07"] = {
        "answer": {"rate_by_origin": {row["origin"]: row["percentage"] for row in q07_rows}},
        "evidence": {"rows": q07_rows},
        "precision": {"percentage": 2, "rate_by_origin": 2},
    }

    availability = []
    for dep_recorded in (False, True):
        for arr_recorded in (False, True):
            # Express both branches explicitly so the table documents availability, not nullness.
            dep_mask = frame["dep_time"].notna().eq(dep_recorded)
            arr_mask = frame["arr_delay"].notna().eq(arr_recorded)
            availability.append({"departure_recorded": dep_recorded, "arrival_delay_recorded": arr_recorded, "count": int((dep_mask & arr_mask).sum())})
    requested = next(row["count"] for row in availability if row["departure_recorded"] and not row["arrival_delay_recorded"])
    answers["Q08"] = {
        "answer": {"departure_recorded_arrival_unknown": requested},
        "evidence": {"rows": availability},
        "precision": {},
    }

    q09 = frame.loc[frame["dep_delay"].ge(15) & frame["arr_delay"].notna(), "arr_delay"]
    early = int(q09.lt(0).sum())
    answers["Q09"] = {
        "answer": {"eligible_count": int(len(q09)), "early_count": early, "percentage": _float(100.0 * early / len(q09))},
        "evidence": {"eligible_count": int(len(q09)), "early_count": early, "percentage": _float(100.0 * early / len(q09))},
        "precision": {"percentage": 2},
    }

    hourly = frame.groupby("hour", sort=True).size()
    max_hour_count = int(hourly.max())
    answers["Q10"] = {
        "answer": {"winning_hours": [int(hour) for hour in hourly[hourly == max_hour_count].index], "max_count": max_hour_count},
        "evidence": {"rows": [{"hour": hour, "count": int(hourly.get(hour, 0))} for hour in range(24)]},
        "precision": {},
    }

    ewr = frame.loc[frame["origin"].eq("EWR")].dropna(subset=["arr_delay", "year", "month", "day"]).copy()
    ewr["scheduled_date"] = pd.to_datetime(ewr[["year", "month", "day"]].rename(columns={"year": "year", "month": "month", "day": "day"})).dt.strftime("%Y-%m-%d")
    daily = ewr.groupby("scheduled_date", sort=True)["arr_delay"].agg(daily_mean_minutes="mean", flight_count="count")
    flight_mean = float(ewr["arr_delay"].mean())
    day_mean = float(daily["daily_mean_minutes"].mean())
    answers["Q11"] = {
        "answer": {"difference_minutes": flight_mean - day_mean},
        "evidence": {
            "summary": {"flight_weighted_mean_minutes": flight_mean, "day_weighted_mean_minutes": day_mean, "eligible_flights": int(len(ewr)), "eligible_days": int(len(daily))},
        },
        "private_verification": {"daily_rows": [{"date": date, "flight_count": int(row.flight_count), "daily_mean_minutes": float(row.daily_mean_minutes)} for date, row in daily.iterrows()]},
        "precision": {"flight_weighted_mean_minutes": 2, "day_weighted_mean_minutes": 2, "difference_minutes": 2, "daily_mean_minutes": 2},
    }

    q12_frame = frame.dropna(subset=["origin", "month", "arr_delay"]).copy()
    q12_frame["quarter"] = ((q12_frame["month"].astype(int) - 1) // 3 + 1).astype(int)
    q12_rows = []
    for origin in EXPECTED_ORIGINS:
        for quarter in range(1, 5):
            values = q12_frame.loc[q12_frame["origin"].eq(origin) & q12_frame["quarter"].eq(quarter), "arr_delay"]
            denominator = int(len(values))
            numerator = int(values.ge(15).sum())
            q12_rows.append({"origin": origin, "quarter": quarter, "late_count": numerator, "observed_count": denominator, "rate_percentage": _float(100.0 * numerator / denominator)})
    rate_lookup = {(row["origin"], row["quarter"]): row["rate_percentage"] for row in q12_rows}
    changes = {origin: rate_lookup[(origin, 3)] - rate_lookup[(origin, 1)] for origin in EXPECTED_ORIGINS}
    max_change = max(changes.values())
    answers["Q12"] = {
        "answer": {"winning_origins": [origin for origin in EXPECTED_ORIGINS if changes[origin] == max_change], "maximum_change_percentage_points": max_change, "change_by_origin": changes},
        "evidence": {"rows": q12_rows, "change_rows": [{"origin": origin, "q3_minus_q1_percentage_points": changes[origin]} for origin in EXPECTED_ORIGINS]},
        "precision": {"rate_percentage": 2, "q3_minus_q1_percentage_points": 2, "maximum_change_percentage_points": 2, "change_by_origin": 2},
    }
    return answers


def generate_reference_key(csv_path: str | Path, question_path: str | Path) -> dict[str, Any]:
    """Generate the private key from the current CSV bytes."""
    from data_team.data import load_flights

    frame = load_flights(csv_path)
    questions = _question_map(Path(question_path))
    calculated = {**_pilot_answers(frame), **_scored_answers(frame)}
    return {
        "version": "offline-milestone-1",
        "data_sha256": sha256_file(csv_path),
        "source_csv": Path(csv_path).name,
        "question_file": Path(question_path).resolve().as_posix(),
        "calculation_notes": {
            "ranking": "Use unrounded values; include all exact ties.",
            "reported_rates_and_means": "Reference values remain unrounded; evaluator accepts values rounded to two decimals where the question requests two decimals.",
            "q07": "Denominator is observed arr_delay by origin; arr_delay >= 15 is late, including equality.",
            "q09": "Eligibility is dep_delay >= 15 and observed arr_delay; early is arr_delay < 0.",
            "q11": "Primary answer is flight-weighted mean minus equally weighted daily mean in minutes; component means and eligible flight/day counts are required evidence. Daily aggregates remain private verification detail.",
            "q12": "Change is Q3 rate minus Q1 rate in percentage points; denominators are observed arr_delay within origin-quarter.",
        },
        "pilots": {question_id: {"id": question_id, "prompt": questions[question_id]["prompt"], **value} for question_id, value in calculated.items() if question_id.startswith("P")},
        "scored": {question_id: {"id": question_id, "prompt": questions[question_id]["prompt"], **value} for question_id, value in calculated.items() if question_id.startswith("Q")},
    }

