from llm_eval.judge import Judge, Rubric


def test_judge_scores_relevant_high():
    judge = Judge(threshold=0.5)
    output = (
        "This answer is highly relevant and stays on topic throughout, "
        "covering relevance and clarity with concrete, well-structured detail "
        "so the reader can follow the reasoning end to end."
    )
    result = judge.score(output, Rubric({"relevance": 1.0, "clarity": 1.0}))
    assert result.passed
    assert result.score >= 0.5


def test_judge_scores_irrelevant_low():
    judge = Judge(threshold=0.5)
    result = judge.score("I cannot help with that.", Rubric({"relevance": 1.0}))
    assert not result.passed
    assert result.score < 0.5


def test_judge_rubric_aggregation():
    # Weights are normalised, so an unbalanced rubric still yields a 0..1 score.
    judge = Judge()
    rubric = Rubric({"relevance": 3.0, "clarity": 1.0})
    weights = rubric.normalised()
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    result = judge.score("A reasonably detailed and clear response.", rubric)
    assert 0.0 <= result.score <= 1.0
    assert set(result.per_criterion) == {"relevance", "clarity"}
