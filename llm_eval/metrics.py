"""Deterministic metrics.

Each metric returns a MetricResult with a 0.0-1.0 score and a short reason, so
pass/fail is auditable rather than a bare boolean. These are the cheap, exact
checks you run before spending tokens on an LLM judge.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass
class MetricResult:
    name: str
    score: float          # 0.0 - 1.0
    passed: bool
    reason: str = ""


def exact_match(output: str, expected: str) -> MetricResult:
    ok = output.strip() == expected.strip()
    return MetricResult("exact_match", 1.0 if ok else 0.0, ok,
                        "identical" if ok else "differs from expected")


def contains_all(output: str, keywords: Iterable[str]) -> MetricResult:
    keywords = list(keywords)
    low = output.lower()
    missing = [k for k in keywords if k.lower() not in low]
    score = (len(keywords) - len(missing)) / len(keywords) if keywords else 1.0
    return MetricResult(
        "contains_all", score, not missing,
        "all keywords present" if not missing else f"missing: {missing}",
    )


def regex_match(output: str, pattern: str) -> MetricResult:
    ok = re.search(pattern, output) is not None
    return MetricResult("regex_match", 1.0 if ok else 0.0, ok,
                        "matched" if ok else f"no match for /{pattern}/")


def json_valid(output: str, required_keys: Optional[Iterable[str]] = None) -> MetricResult:
    try:
        obj = json.loads(output)
    except (ValueError, TypeError) as exc:
        return MetricResult("json_valid", 0.0, False, f"invalid json: {exc}")
    if required_keys:
        missing = [k for k in required_keys if k not in obj]
        if missing:
            return MetricResult("json_valid", 0.5, False, f"missing keys: {missing}")
    return MetricResult("json_valid", 1.0, True, "valid json")


def no_forbidden(output: str, forbidden: Iterable[str]) -> MetricResult:
    low = output.lower()
    hits = [f for f in forbidden if f.lower() in low]
    return MetricResult(
        "no_forbidden", 0.0 if hits else 1.0, not hits,
        "clean" if not hits else f"contains forbidden: {hits}",
    )


def length_within(output: str, max_chars: int, min_chars: int = 0) -> MetricResult:
    n = len(output)
    ok = min_chars <= n <= max_chars
    return MetricResult("length_within", 1.0 if ok else 0.0, ok,
                        f"{n} chars (allowed {min_chars}-{max_chars})")


# name -> callable, so metrics can be driven from a dataset config.
REGISTRY = {
    "exact_match": exact_match,
    "contains_all": contains_all,
    "regex_match": regex_match,
    "json_valid": json_valid,
    "no_forbidden": no_forbidden,
    "length_within": length_within,
}


def run_metrics(output: str, checks: dict) -> List[MetricResult]:
    """Run a dict of {metric_name: kwargs} against one output."""
    results = []
    for name, kwargs in checks.items():
        fn = REGISTRY[name]
        kwargs = dict(kwargs or {})
        results.append(fn(output, **kwargs))
    return results
