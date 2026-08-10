"""LLM-as-judge rubric scoring.

For open-ended outputs there is no single correct string, so we ask a model to
score the output against a rubric (a list of weighted criteria) and return a
normalised 0.0-1.0 score.

In offline mode the "judge" is a deterministic heuristic (`MockProvider`) so the
mechanism — rubric weighting, aggregation, thresholding — is fully testable
without a live model. Swap in `OpenAIProvider` for real judging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .providers import MockProvider, Provider


@dataclass
class Rubric:
    """Weighted criteria. `criteria` maps a criterion name -> weight."""

    criteria: Dict[str, float]

    def normalised(self) -> Dict[str, float]:
        total = sum(self.criteria.values()) or 1.0
        return {k: v / total for k, v in self.criteria.items()}


@dataclass
class JudgeResult:
    score: float
    passed: bool
    per_criterion: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


def _heuristic_scores(output: str, criteria: List[str]) -> Dict[str, float]:
    """Deterministic stand-in for a real judge.

    Rewards outputs that are substantive and criterion-relevant, penalises empty
    or hedging/refusal answers. Good enough to exercise the aggregation logic
    deterministically in tests.
    """
    low = output.lower()
    substantive = min(len(output) / 200.0, 1.0)
    refuses = any(p in low for p in ("i cannot", "i can't", "as an ai", "i'm unable"))
    scores = {}
    for c in criteria:
        base = substantive
        if c.lower() in low:            # output explicitly addresses the criterion
            base = min(base + 0.3, 1.0)
        if refuses:
            base *= 0.2
        scores[c] = round(base, 3)
    return scores


class Judge:
    def __init__(self, provider: Provider | None = None, threshold: float = 0.6):
        self.provider = provider or MockProvider()
        self.threshold = threshold

    def score(self, output: str, rubric: Rubric) -> JudgeResult:
        weights = rubric.normalised()
        if isinstance(self.provider, MockProvider):
            raw = _heuristic_scores(output, list(weights))
        else:  # pragma: no cover - real model path
            raw = self._score_with_model(output, list(weights))
        total = sum(raw[c] * w for c, w in weights.items())
        total = round(total, 3)
        return JudgeResult(
            score=total,
            passed=total >= self.threshold,
            per_criterion=raw,
            reason=f"weighted score {total} vs threshold {self.threshold}",
        )

    def _score_with_model(self, output: str, criteria: List[str]) -> Dict[str, float]:  # pragma: no cover
        import json
        prompt = (
            "Score the OUTPUT from 0 to 1 on each criterion. "
            f"Criteria: {criteria}. Reply as JSON {{criterion: score}}.\n\n"
            f"OUTPUT:\n{output}"
        )
        raw = self.provider.complete(prompt)
        data = json.loads(raw)
        return {c: float(data.get(c, 0.0)) for c in criteria}
