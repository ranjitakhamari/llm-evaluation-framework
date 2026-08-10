"""llm_eval — a small, offline-friendly LLM evaluation framework.

Three layers of checks:
  1. Deterministic metrics (exact / contains / regex / json / forbidden / length).
  2. LLM-as-judge rubric scoring for open-ended, non-deterministic outputs.
  3. Regression baselines so a new run can be compared against a known-good run.

Everything runs in an offline MOCK mode by default (no API key required), so the
whole suite can be cloned and `pytest`-ed green with zero credentials.
"""

__version__ = "0.1.0"
