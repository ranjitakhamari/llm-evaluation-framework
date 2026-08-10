"""Ties the pieces together: dataset -> provider -> metrics + judge -> scores.

A dataset is JSONL, one case per line:

    {"id": "...", "prompt": "...",
     "mock_output": "...",                 # canned answer used in offline mode
     "metrics": {"contains_all": {"keywords": [...]}},
     "rubric": {"relevance": 1.0, "clarity": 1.0}}   # optional

The per-case score is the mean of all deterministic metric scores and the judge
score (when a rubric is given), giving one comparable number per case for the
regression baseline.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .judge import Judge, Rubric
from .metrics import MetricResult, run_metrics
from .providers import MockProvider, Provider


@dataclass
class CaseResult:
    case_id: str
    output: str
    score: float
    metric_results: List[MetricResult] = field(default_factory=list)
    judge_score: Optional[float] = None
    passed: bool = True


def load_dataset(path: str) -> List[dict]:
    cases = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _default_provider(cases: List[dict]) -> Provider:
    """Seed a MockProvider from each case's canned `mock_output`."""
    responses = {c["prompt"]: c.get("mock_output", "") for c in cases if "prompt" in c}
    return MockProvider(responses=responses)


class Evaluator:
    def __init__(self, provider: Optional[Provider] = None,
                 judge: Optional[Judge] = None, pass_threshold: float = 0.6):
        self.provider = provider
        self.judge = judge or Judge()
        self.pass_threshold = pass_threshold

    def run(self, cases: List[dict]) -> List[CaseResult]:
        provider = self.provider or _default_provider(cases)
        results: List[CaseResult] = []
        for case in cases:
            output = provider.complete(case["prompt"])
            metric_results = run_metrics(output, case.get("metrics", {}))
            component_scores = [m.score for m in metric_results]

            judge_score = None
            if case.get("rubric"):
                jr = self.judge.score(output, Rubric(case["rubric"]))
                judge_score = jr.score
                component_scores.append(judge_score)

            score = round(sum(component_scores) / len(component_scores), 3) if component_scores else 0.0
            results.append(CaseResult(
                case_id=case["id"],
                output=output,
                score=score,
                metric_results=metric_results,
                judge_score=judge_score,
                passed=score >= self.pass_threshold,
            ))
        return results

    @staticmethod
    def scores(results: List[CaseResult]) -> Dict[str, float]:
        return {r.case_id: r.score for r in results}
