# llm-evaluation-framework

[![CI](https://github.com/ranjitakhamari/llm-evaluation-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/ranjitakhamari/llm-evaluation-framework/actions/workflows/ci.yml)

A small, practical framework for **evaluating LLM outputs** with three complementary layers:

1. **Deterministic metrics** — cheap, exact checks (`exact_match`, `contains_all`, `regex_match`, `json_valid`, `no_forbidden`, `length_within`). Run these first; they cost nothing.
2. **LLM-as-judge rubric scoring** — for open-ended answers where there is no single correct string, score the output against a *weighted rubric* and normalise to `0.0–1.0`.
3. **Regression baselines** — non-deterministic outputs can't be pinned to an exact string, so we pin their **scores**. A later run is compared case-by-case and any drop beyond a tolerance is flagged.

## Why this design

- **Offline mock mode by default.** No API key is required. `MockProvider` returns deterministic canned outputs and the judge falls back to a deterministic heuristic, so anyone can `git clone` and get a green `pytest` with **zero credentials** — while the exact same code paths (metrics, rubric weighting, baseline comparison) are exercised. Swap in `OpenAIProvider` (set `OPENAI_API_KEY`) for live evaluation.
- **Auditable, not boolean.** Every metric returns a score *and a reason*, so a failing case tells you why.

## Layout

```
llm_eval/
  providers.py   MockProvider (offline) + lazy OpenAIProvider
  metrics.py     deterministic checks, each returning a MetricResult
  judge.py       Rubric + Judge (weighted, normalised rubric scoring)
  baseline.py    load/save/compare regression baselines
  evaluator.py   dataset -> provider -> metrics + judge -> per-case score
  cli.py         command-line runner
data/
  dataset.jsonl  sample evaluation cases
  baseline.json  committed known-good scores
tests/           14 tests, all green offline
```

## Quick start

```bash
python -m pip install -r requirements.txt

# run the suite offline and compare against the baseline
python -m llm_eval.cli --dataset data/dataset.jsonl --baseline data/baseline.json

# re-generate the baseline after an intentional change
python -m llm_eval.cli --update-baseline

# run the tests
python -m pytest -q
```

The CLI exits non-zero if any case regresses versus the baseline, so it drops
straight into CI as a quality gate.

## Extending

- Add a metric: write a function returning `MetricResult` in `metrics.py` and add it to `REGISTRY`.
- Add cases: append JSONL lines to `data/dataset.jsonl` (fields: `id`, `prompt`, `mock_output`, `metrics`, optional `rubric`).
- Use a real model: `--provider openai` with `OPENAI_API_KEY` set.
