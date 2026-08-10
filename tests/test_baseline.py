import os

from llm_eval.baseline import compare, load_baseline, save_baseline


def test_baseline_load():
    here = os.path.dirname(os.path.dirname(__file__))
    baseline = load_baseline(os.path.join(here, "data", "baseline.json"))
    assert "capital-france" in baseline
    assert all(0.0 <= v <= 1.0 for v in baseline.values())


def test_baseline_detects_regression():
    baseline = {"a": 0.90, "b": 0.80}
    new = {"a": 0.90, "b": 0.60}          # b dropped 0.20
    regs = compare(baseline, new, tolerance=0.05)
    assert len(regs) == 1
    assert regs[0].case_id == "b"
    assert regs[0].delta < 0


def test_baseline_no_regression_within_tolerance(tmp_path):
    baseline = {"a": 0.90, "b": 0.80}
    new = {"a": 0.88, "b": 0.79}          # small dips, within tolerance
    assert compare(baseline, new, tolerance=0.05) == []

    # round-trip save/load
    path = tmp_path / "b.json"
    save_baseline(str(path), new)
    assert load_baseline(str(path)) == new
