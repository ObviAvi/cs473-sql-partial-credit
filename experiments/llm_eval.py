"""Zero-shot LLM grades for every training pair (Approach 6 LLM feature).

The prompt contains no training grades, so one grade per pair serves every
CV fold without leakage. Results are saved (results/llm_<model>.csv) because
they cost API calls; CV experiments read them instead of calling the API.

Usage: .part2-venv/Scripts/python experiments/llm_eval.py qwen3.8:27b [--limit N]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SUBMISSION = HERE.parent / "submission"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SUBMISSION))
import harness  # noqa: E402
import llm_grader  # noqa: E402


def llm_file(model: str) -> Path:
    return harness.RESULTS / f"llm_{model.replace(':', '_')}.csv"


def load_llm(spec: str) -> dict[str, float]:
    """Training id -> saved LLM grade (NaN where the LLM gave none).
    spec "a+b": mean of the models' grades, NaN unless every model graded the pair."""
    grades = [pd.read_csv(llm_file(m), dtype={"id": str}).set_index("id")["llm_grade"] for m in spec.split("+")]
    return pd.concat(grades, axis=1).mean(axis=1, skipna=False).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    args = ap.parse_args()
    from credentials import API_KEY

    df = harness.load_data()
    if args.limit:
        df = df.iloc[:args.limit]
    rows = harness.rows_of(df)
    t0 = time.time()
    g = llm_grader.grade(rows, API_KEY, max_calls=1000, deadline=t0 + 3600, hard_deadline=t0 + 4000,
                         model=args.model)
    print(f"{time.time() - t0:.0f}s, graded {np.isfinite(g).sum()}/{len(g)}")
    if not args.limit:
        pd.DataFrame({"id": df["id"], "llm_grade": g}).to_csv(llm_file(args.model), index=False)
    m = np.isfinite(g)
    if m.sum() > 2:
        y = df["grade"].to_numpy()[m]
        print(f"raw LLM grade: RMSE {harness.metrics(y, g[m])['rmse']:.2f}, "
              f"pearson {np.corrcoef(y, g[m])[0, 1]:+.3f}, mean {g[m].mean():.1f} (true {y.mean():.1f})")


if __name__ == "__main__":
    main()
