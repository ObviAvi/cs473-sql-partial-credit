"""Approach 6 candidates under distribution shift: leave-one-homework-out CV.

The leaderboard RMSEs are 1.5-3 points worse than fold/gfold CV for every
method, which points to a test set that differs from the training rows. Holding
out a whole homework (different questions, a different grade level: HW4 mean 82
vs 69-72 for HW1-3) is the hardest shift we can simulate locally. Reports per
candidate: mean RMSE over the four held-out homeworks, the mean signed bias
(mean prediction - mean grade) and pooled Pearson, next to fold and gfold CV.

Usage: .part2-venv/Scripts/python experiments/shift_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import harness  # noqa: E402
from open_model import OpenModel  # noqa: E402
from tune_open import FEATURE_SETS  # noqa: E402


def loho(fp, df):
    oof = np.full(len(df), np.nan)
    rmse, bias = [], []
    for hw in sorted(df["hw_num"].unique()):
        va = (df["hw_num"] == hw).to_numpy()
        p = np.asarray(fp(df[~va].reset_index(drop=True), df[va].reset_index(drop=True)), dtype=float)
        oof[va] = p
        y = df.loc[va, "grade"].to_numpy()
        rmse.append(harness.metrics(y, p)["rmse"])
        bias.append(p.mean() - y.mean())
    return {"loho_rmse": float(np.mean(rmse)), "loho_bias": [round(b, 1) for b in bias],
            "loho_pearson": float(np.corrcoef(oof, df["grade"])[0, 1]),
            "per_hw": [round(r, 2) for r in rmse]}


def open_fp(cfg):
    return lambda tr, va: OpenModel(cfg).fit(harness.rows_of(tr), tr["grade"]).predict_scores(harness.rows_of(va))


def average(*fps):
    return lambda tr, va: np.mean([fp(tr, va) for fp in fps], axis=0)


def candidates():
    forest = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    ridge = {**forest, "groups": FEATURE_SETS["everything"], "model": "ridge", "alpha": 100}
    ridge_small = {**forest, "groups": FEATURE_SETS["dist+missing+clause_ins_rem+size"], "model": "ridge", "alpha": 100}
    c = {
        "constant: training mean": lambda tr, va: np.full(len(va), tr["grade"].mean()),
        "forest (submitted, LB 17.67)": open_fp(forest),
        "forest leaf=5": open_fp({**forest, "min_leaf": 5}),
        "forest leaf=10": open_fp({**forest, "min_leaf": 10}),
        "ridge everything a=100 (old LB 18.73 was another ridge)": open_fp(ridge),
        "ridge dist+missing+ins_rem+size a=100": open_fp(ridge_small),
        "forest + ridge average": average(open_fp(forest), open_fp(ridge)),
    }
    return c


def main():
    df = harness.load_data()
    rows = []
    for name, fp in candidates().items():
        a = harness.cross_validate(fp, df, name, verbose=False)
        g = harness.cross_validate(fp, df, name, split="gfold", verbose=False)
        rows.append({"candidate": name, "fold": a["fold_rmse_mean"], "gfold": g["fold_rmse_mean"], **loho(fp, df)})
        print(rows[-1], flush=True)
    t = pd.DataFrame(rows).sort_values("loho_rmse")
    t.to_csv(harness.RESULTS / "shift_eval.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
