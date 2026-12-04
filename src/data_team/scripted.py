"""Small deterministic model adapter used only for offline controller tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


PILOT_P01_CODE = """destinations = sorted(df['dest'].dropna().astype(str).unique().tolist())
print(json.dumps({'answer': {'distinct_count': len(destinations)}, 'evidence': {'destinations': destinations}}))
"""

PILOT_P01_CHECK_CODE = """print(json.dumps({'distinct_count_check': int(df['dest'].nunique(dropna=True))}))
"""

PILOT_P02_CODE = """eligible = df['distance'].notna() & df['air_time'].notna() & df['air_time'].gt(0)
speed_mph = df.loc[eligible, 'distance'] * 60.0 / df.loc[eligible, 'air_time']
result = {'answer': {'eligible_count': int(len(speed_mph)), 'median_mph': float(speed_mph.median())}, 'evidence': {'eligible_count': int(len(speed_mph)), 'median_mph': float(speed_mph.median())}}
print(json.dumps(result))
"""

PILOT_P02_CHECK_CODE = """eligible = df['distance'].notna() & df['air_time'].notna() & df['air_time'].gt(0)
speed_mph = df.loc[eligible, 'distance'] * 60.0 / df.loc[eligible, 'air_time']
print(json.dumps({'eligible_count_check': int(len(speed_mph)), 'median_mph_check': float(speed_mph.median())}))
"""


@dataclass
class ScriptedModelAdapter:
    """Return a predetermined action sequence and never call a model API."""

    actions: list[dict[str, Any]]
    name: str = "scripted-offline"

    def __post_init__(self) -> None:
        self._remaining = list(self.actions)
        self.requested_stages: list[str] = []

    def next(self, stage: str, context: dict[str, Any] | None = None, tool_dispatch: Any = None) -> dict[str, Any]:
        if not self._remaining:
            raise RuntimeError(f"scripted adapter exhausted before stage {stage!r}")
        action = self._remaining.pop(0)
        if action.get("stage") != stage:
            raise RuntimeError(f"scripted stage mismatch: expected {stage!r}, got {action.get('stage')!r}")
        self.requested_stages.append(stage)
        return action


def json_candidate_output(candidate: dict[str, Any]) -> str:
    return json.dumps(candidate, sort_keys=True)

