import os

from llm_eval.baseline import compare, load_baseline
from llm_eval.evaluator import Evaluator, load_dataset

HERE = os.path.dirname(os.path.dirname(__file__))


def _cases():
    return load_dataset(os.path.join(HERE, "data", "dataset.jsonl"))


def test_evaluator_runs_dataset():
    results = Evaluator().run(_cases())
    ids = {r.case_id for r in results}
    assert ids == {"capital-france", "json-user-object", "safe-summary",
                   "iso-date", "exact-ack"}
    assert all(0.0 <= r.score <= 1.0 for r in results)
    # deterministic exact-match case should be perfect
    ack = next(r for r in results if r.case_id == "exact-ack")
    assert ack.score == 1.0


def test_evaluator_end_to_end_with_baseline():
    results = Evaluator().run(_cases())
    scores = Evaluator.scores(results)
    baseline = load_baseline(os.path.join(HERE, "data", "baseline.json"))
    # committed baseline was generated from this same offline run -> no regressions
    assert compare(baseline, scores, tolerance=0.05) == []
