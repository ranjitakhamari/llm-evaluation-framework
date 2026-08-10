"""Regression baselines.

Non-deterministic model outputs can't be pinned to an exact string, so instead we
pin their *scores*. A baseline stores the score each case earned on a known-good
run; a later run is compared case-by-case and any drop beyond `tolerance` is
flagged as a regression.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Regression:
    case_id: str
    baseline_score: float
    new_score: float
    delta: float


def load_baseline(path: str) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # accept either {"cases": {...}} or a flat {id: score} map
    return data.get("cases", data)


def save_baseline(path: str, scores: Dict[str, float]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"cases": scores}, fh, indent=2, sort_keys=True)


def compare(baseline: Dict[str, float], new_scores: Dict[str, float],
            tolerance: float = 0.05) -> List[Regression]:
    """Return cases whose score dropped by more than `tolerance` vs baseline."""
    regressions: List[Regression] = []
    for case_id, base in baseline.items():
        if case_id not in new_scores:
            continue
        new = new_scores[case_id]
        delta = round(new - base, 4)
        if delta < -tolerance:
            regressions.append(Regression(case_id, base, new, delta))
    return regressions
