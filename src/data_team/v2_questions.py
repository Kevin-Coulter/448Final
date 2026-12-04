"""Public V2 question wording and response-shape revisions.

This module contains no reference values.  It makes the requested answer shape
explicit so the controller can reject a list/object substitution before private
scoring, while leaving the intended task population unchanged.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


FIELD_SHAPES: dict[str, dict[str, str]] = {
    "P01": {"answer.distinct_count": "integer", "evidence.destinations": "array"},
    "P02": {"answer.eligible_count": "integer", "answer.median_mph": "number", "evidence.eligible_count": "integer", "evidence.median_mph": "number"},
    "Q01": {"answer.counts_by_origin": "object", "answer.total_count": "integer", "evidence.rows": "array", "evidence.total_count": "integer"},
    "Q02": {"answer.winning_months": "array", "answer.max_count": "integer", "evidence.rows": "array"},
    "Q03": {"answer.maximum_distance_miles": "number", "answer.winning_routes": "array", "answer.eligible_count": "integer", "evidence.rows": "array", "evidence.eligible_count": "integer"},
    "Q04": {"answer.winning_carriers": "array", "answer.max_distinct_destinations": "integer", "evidence.rows": "array"},
    "Q05": {"answer.aircraft_at_all_three_origins": "integer", "evidence.rows": "array"},
    "Q06": {"answer.winning_carriers": "array", "answer.lowest_mean_minutes": "number", "evidence.rows": "array"},
    "Q07": {"answer.rate_by_origin": "object", "evidence.rows": "array"},
    "Q08": {"answer.departure_recorded_arrival_unknown": "integer", "evidence.rows": "array"},
    "Q09": {"answer.eligible_count": "integer", "answer.early_count": "integer", "answer.percentage": "number", "evidence.eligible_count": "integer", "evidence.early_count": "integer", "evidence.percentage": "number"},
    "Q10": {"answer.winning_hours": "array", "answer.max_count": "integer", "evidence.rows": "array"},
    "Q11": {"answer.difference_minutes": "number", "evidence.summary": "object"},
    "Q12": {"answer.winning_origins": "array", "answer.maximum_change_percentage_points": "number", "answer.change_by_origin": "object", "evidence.rows": "array", "evidence.change_rows": "array"},
}


FORMAT_NOTES = {
    "P01": "The answer is a scalar integer and evidence.destinations is an array of identifiers.",
    "P02": "The answer contains one integer and one numeric median; evidence repeats those bounded aggregates.",
    "Q01": "Return answer.counts_by_origin as an object keyed by airport, not a list. Evidence has one row per airport.",
    "Q02": "Return all tied winning_months as an array. Evidence has one row per month, not one row per flight.",
    "Q03": "Return one winning_routes object per distinct maximum-distance route pair. Evidence has one row per distinct route, never one row per flight record.",
    "Q04": "Return all tied winning_carriers as an array. Evidence has one row per carrier.",
    "Q05": "Return the exact-three-origin count as an integer. Evidence has one row for origin counts one, two, and three.",
    "Q06": "Return all tied winning_carriers as an array. Evidence has one row per eligible carrier.",
    "Q07": "Return answer.rate_by_origin as an object keyed by airport, not a list. Evidence has one row per airport.",
    "Q08": "Return the requested scalar and exactly four evidence rows for the two boolean availability dimensions.",
    "Q09": "Return three scalar numeric aggregates; do not print a row for every flight.",
    "Q10": "Return all tied winning_hours as an array. Evidence has one row per hour, not one row per flight.",
    "Q11": "Return the scalar difference and a bounded summary object containing only the requested component means and counts.",
    "Q12": "Return all tied winning_origins as an array, change_by_origin as an object keyed by origin, and bounded rows for origin-quarter and Q3-minus-Q1 summaries.",
}


def build_v2_questions(source_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    source = json.loads(Path(source_path).read_text(encoding="utf-8"))
    result: dict[str, Any] = {"version": "v2-frozen-public-questions", "pilots": [], "scored": [], "ambiguity_example": source.get("ambiguity_example")}
    for group in ("pilots", "scored"):
        for original in source[group]:
            item = copy.deepcopy(original)
            item["workflow_revision"] = "v2"
            item["prompt"] = f"{item['prompt']} Return only one compact JSON object with answer and evidence; do not print prose or unbounded intermediate tables. {FORMAT_NOTES[item['id']]}"
            contract = item.setdefault("output_contract", {})
            contract["field_shapes"] = FIELD_SHAPES[item["id"]]
            contract["public_submission_format"] = "The top-level value must contain answer and evidence objects. Follow field_shapes exactly; evidence must be bounded to the requested aggregates or keyed rows."
            result[group].append(item)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result
