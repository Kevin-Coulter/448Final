"""Loading, profiling, and verifying the supplied flights CSV."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


RAW_INDEX_COLUMN = "rownames"
ANALYTICAL_COLUMNS = [
    "year", "month", "day", "dep_time", "sched_dep_time", "dep_delay",
    "arr_time", "sched_arr_time", "arr_delay", "carrier", "flight", "tailnum",
    "origin", "dest", "air_time", "distance", "hour", "minute", "time_hour",
]
EXPECTED_ORIGINS = ["EWR", "JFK", "LGA"]


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of *path* without changing or rewriting it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_flights(path: str | Path, *, verify_export_index: bool = True) -> pd.DataFrame:
    """Load the local CSV and return its 19-column analytical dataframe.

    The exported ``rownames`` field is checked as an identity column and then
    excluded. All other values are read as supplied: missing values, negative
    delays, repeated records, and repeated identifiers are retained.
    """
    csv_path = Path(path)
    raw = pd.read_csv(csv_path, keep_default_na=True)
    if RAW_INDEX_COLUMN not in raw.columns:
        raise ValueError(f"Expected exported row-index column {RAW_INDEX_COLUMN!r}")
    observed_analytical = [column for column in raw.columns if column != RAW_INDEX_COLUMN]
    if observed_analytical != ANALYTICAL_COLUMNS:
        raise ValueError(f"Analytical columns do not match supplied schema: {observed_analytical!r}")
    if verify_export_index:
        index = raw[RAW_INDEX_COLUMN]
        expected = pd.Series(range(1, len(raw) + 1), dtype=index.dtype)
        if not index.equals(expected):
            mismatch = index[index.ne(expected)].head(5).tolist()
            raise ValueError(f"rownames is not the identity sequence 1..n; mismatches: {mismatch!r}")
    return raw.loc[:, ANALYTICAL_COLUMNS].copy()


def deterministic_sample(frame: pd.DataFrame, rows: int = 5) -> list[dict[str, Any]]:
    """Return a compact JSON-safe sample in source order."""
    sample = frame.head(rows).copy().where(lambda value: value.notna(), None)
    return json.loads(sample.to_json(orient="records", date_format="iso"))


def _check(expected: Any, observed: Any) -> dict[str, Any]:
    return {"expected": expected, "observed": observed, "passed": expected == observed}


def profile_dataset(path: str | Path) -> dict[str, Any]:
    """Build the reproducibility manifest and verification profile."""
    csv_path = Path(path)
    frame = load_flights(csv_path)
    raw_columns = list(pd.read_csv(csv_path, nrows=0).columns)
    missing = {column: int(frame[column].isna().sum()) for column in frame.columns}
    year_values = sorted(frame["year"].dropna().astype(int).unique().tolist())
    origins = sorted(frame["origin"].dropna().astype(str).unique().tolist())
    row_index = pd.read_csv(csv_path, usecols=[RAW_INDEX_COLUMN])[RAW_INDEX_COLUMN]
    checks = {
        "row_count": _check(336_776, int(len(frame))),
        "analytical_field_count": _check(19, len(frame.columns)),
        "year_coverage": _check([2013], year_values),
        "origin_airports": _check(EXPECTED_ORIGINS, origins),
        "missing_departure_time": _check(8_255, missing["dep_time"]),
        "missing_arrival_delay": _check(9_430, missing["arr_delay"]),
        "export_row_index_identity": _check(
            True, bool(row_index.equals(pd.Series(range(1, len(frame) + 1), dtype=row_index.dtype)))
        ),
    }
    return {
        "local_filename": csv_path.name,
        "byte_size": csv_path.stat().st_size,
        "sha256": sha256_file(csv_path),
        "source": {
            "local_copy_supplied": True,
            "declared_full_csv_url": "https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv",
            "documentation_source_url": "https://www.transtats.bts.gov/DL_SelectFields.asp?Table_ID=236",
            "retrieval_date": "unknown",
            "source_revision": "unknown",
        },
        "raw_columns": raw_columns,
        "analytical_columns": list(frame.columns),
        "row_count": len(frame),
        "missing_counts": missing,
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "loader_transformations": [
            "Read the local CSV with pandas.read_csv and default missing-value recognition.",
            "Verified rownames is the identity sequence 1..n.",
            "Excluded rownames from the analytical dataframe; no analytical rows or values were filtered.",
            "Retained missing values, negative delays, repeated records, and repeated identifiers.",
        ],
        "checks": checks,
        "deterministic_sample": deterministic_sample(frame),
    }

