"""Create the concise public dictionary supplied to future agents."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .data import deterministic_sample


FIELD_DESCRIPTIONS = {
    "year": "Departure year.", "month": "Departure month number.",
    "day": "Day of month for the departure date.",
    "dep_time": "Actual local departure time, HHMM/HMM encoding; missing when unrecorded.",
    "sched_dep_time": "Scheduled local departure time, HHMM/HMM encoding.",
    "dep_delay": "Signed departure delay in minutes; negative means early.",
    "arr_time": "Actual local arrival time, HHMM/HMM encoding; missing when unrecorded.",
    "sched_arr_time": "Scheduled local arrival time, HHMM/HMM encoding.",
    "arr_delay": "Signed arrival delay in minutes; negative means early; missing when unrecorded.",
    "carrier": "Two-letter carrier abbreviation.", "flight": "Flight number; values may repeat.",
    "tailnum": "Aircraft tail identifier; values may repeat and can be missing.",
    "origin": "NYC departure airport code (EWR, JFK, or LGA).", "dest": "Destination airport code.",
    "air_time": "Time in the air in minutes.", "distance": "Origin-destination distance in miles.",
    "hour": "Scheduled departure hour, with midnight represented as hour 0.",
    "minute": "Scheduled departure minute within the hour.",
    "time_hour": "Scheduled departure date/hour timestamp in local-time context.",
}


def build_dictionary(frame: pd.DataFrame) -> dict[str, Any]:
    """Return public metadata without benchmark answers or solution hints."""
    return {
        "dataset": "nycflights13 flights table, local supplied CSV",
        "dimensions": {"rows": int(len(frame)), "columns": int(len(frame.columns))},
        "columns": [
            {"name": column, "pandas_dtype": str(frame[column].dtype),
             "missing_count": int(frame[column].isna().sum()),
             "description": FIELD_DESCRIPTIONS[column]}
            for column in frame.columns
        ],
        "general_notes": [
            "One row represents one flight record.",
            "HHMM/HMM times are local clock encodings, not elapsed minutes.",
            "Delay and air_time values are minutes; distance is miles.",
            "The table omits explicit cancellation and diversion indicators.",
            "The inclusive delayed-arrival threshold is 15 minutes when a question specifies it.",
            "Scheduled fields describe the plan; actual fields describe recorded events.",
        ],
        "deterministic_sample": deterministic_sample(frame),
    }

