"""Command-line runner.

    python -m llm_eval.cli --dataset data/dataset.jsonl --baseline data/baseline.json

Runs the dataset in offline mock mode, prints a per-case table, compares against
the regression baseline, and exits non-zero if any case regressed (handy for CI).
Use --update-baseline to rewrite the baseline from the current run.
"""

from __future__ import annotations

import argparse
import sys

from .baseline import compare, load_baseline, save_baseline
from .evaluator import Evaluator, load_dataset
from .providers import get_provider


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the LLM evaluation suite.")
    parser.add_argument("--dataset", default="data/dataset.jsonl")
    parser.add_argument("--baseline", default="data/baseline.json")
    parser.add_argument("--provider", default="mock", help="mock | openai")
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args(argv)

    cases = load_dataset(args.dataset)
    provider = get_provider(args.provider) if args.provider != "mock" else None
    results = Evaluator(provider=provider).run(cases)

    print(f"{'case':<28}{'score':>8}  status")
    print("-" * 46)
    for r in results:
        print(f"{r.case_id:<28}{r.score:>8.3f}  {'PASS' if r.passed else 'FAIL'}")

    scores = Evaluator.scores(results)

    if args.update_baseline:
        save_baseline(args.baseline, scores)
        print(f"\nBaseline updated -> {args.baseline}")
        return 0

    try:
        baseline = load_baseline(args.baseline)
    except FileNotFoundError:
        print("\nNo baseline found; run with --update-baseline to create one.")
        return 0

    regressions = compare(baseline, scores, tolerance=args.tolerance)
    if regressions:
        print("\nREGRESSIONS:")
        for reg in regressions:
            print(f"  {reg.case_id}: {reg.baseline_score:.3f} -> "
                  f"{reg.new_score:.3f} ({reg.delta:+.3f})")
        return 1

    print("\nNo regressions vs baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
