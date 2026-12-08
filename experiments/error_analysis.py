"""Error analysis for the report, on the fold-split out-of-fold predictions
written by report_tables.py (results/report/oof_predictions.csv).

  1. error by slice (homework, database, true-grade bin): RMSE and bias
     (mean prediction - mean grade) for Approach 6 and the mean baseline
  2. rows where q and r are identical after whitespace/case normalization
  3. rows whose student query does not parse (token-Levenshtein fallback)
  4. the largest Approach 6 errors, each explained by the model of its own
     CV fold (OpenModel.explain: base + per-feature contributions)
  5. under-prediction: counts by size, and per approach

Outputs: results/report/errors.md, results/report/error_slices.csv,
results/report/largest_errors.csv

Usage: .part2-venv/bin/python experiments/error_analysis.py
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
from pair_models import parsed_pair  # noqa: E402
from report_tables import md  # noqa: E402

OUT = harness.RESULTS / "report"
SIX = "6: Random forest (open)"
N_LARGEST = 10


def norm_sql(s: str) -> str:
    return " ".join(s.split()).lower().rstrip(";").strip()


def slices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(grade_bin=pd.cut(df["grade"], [-1, 49.9, 69.9, 84.9, 100],
                                    labels=["0-49", "50-69", "70-84", "85-100"]))
    rows = []
    for by in ("hw_num", "db", "grade_bin"):
        for val, g in df.groupby(by, observed=True):
            r = {"slice": by, "value": str(val), "n": len(g), "mean_grade": g["grade"].mean()}
            for name, col in (("six", SIX), ("mean", "mean_baseline")):
                err = g[col] - g["grade"]
                r[f"{name}_rmse"] = float(np.sqrt((err ** 2).mean()))
                r[f"{name}_bias"] = float(err.mean())
            rows.append(r)
    return pd.DataFrame(rows)


def explain_in_fold(df: pd.DataFrame, cfg: dict, ids: list[str]) -> dict:
    """Fit Approach 6 on the other folds and explain each requested row."""
    out = {}
    for f in sorted(df.loc[df["id"].isin(ids), "fold"].unique()):
        tr = df[df["fold"] != f]
        model = OpenModel(cfg).fit(harness.rows_of(tr), tr["grade"])
        va = df[(df["fold"] == f) & df["id"].isin(ids)]
        for row in harness.rows_of(va):
            out[row["id"]] = model.explain(row)
    return out


def top_contribs(e: dict, k: int = 3) -> str:
    if "contributions" not in e:
        return e.get("fallback", "")
    c = sorted(e["contributions"].items(), key=lambda kv: -abs(kv[1]))[:k]
    return f"base {e['intercept']:.1f}; " + ", ".join(f"{n} {v:+.1f}" for n, v in c)


def main():
    df = harness.load_data()
    oof = pd.read_csv(OUT / "oof_predictions.csv", dtype={"id": str})
    df = df.merge(oof.drop(columns=["question", "grade"]), on="id", validate="one_to_one")
    # mean baseline out of fold (training-fold mean)
    df["mean_baseline"] = np.nan
    for f in range(harness.N_FOLDS):
        va = df["fold"] == f
        df.loc[va, "mean_baseline"] = df.loc[~va, "grade"].mean()
    df["db"] = df["db_instance_path"].map(lambda p: Path(p).stem)
    df["err"] = df[SIX] - df["grade"]
    cfg = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    approaches = [c for c in oof.columns if c[:2] in ("1A", "1B", "2:", "3:", "6:")]

    # 1. slices
    sl = slices(df)
    sl.to_csv(OUT / "error_slices.csv", index=False)

    # 2. identical q and r
    same = df[df["q"].map(norm_sql) == df["r"].map(norm_sql)]
    # 3. unparseable
    bad = df[[parsed_pair(q, r) is None for q, r in zip(df["q"], df["r"])]]

    # 4. largest errors, explained
    big = df.reindex(df["err"].abs().sort_values(ascending=False).index).head(N_LARGEST)
    ex = explain_in_fold(df, cfg, big["id"].tolist())
    big = big.assign(explanation_model=big["id"].map(lambda i: top_contribs(ex[i])),
                     ta_note=big["explanation"].str.replace(r"\s+", " ", regex=True).str[:160],
                     q_short=big["q"].map(lambda s: " ".join(s.split())[:120]),
                     r_short=big["r"].map(lambda s: " ".join(s.split())[:120]))
    big[["id", "question", "grade", SIX, "err", "explanation_model", "ta_note", "q_short", "r_short"]] \
        .to_csv(OUT / "largest_errors.csv", index=False)

    # 5. under-prediction
    under = []
    for a in approaches + ["mean_baseline"]:
        e = df[a] - df["grade"]
        under.append({"approach": a, "under": int((e < 0).sum()), "over": int((e > 0).sum()),
                      "under_by_>20": int((e < -20).sum()), "over_by_>20": int((e > 20).sum()),
                      "mean_under_size": float(-e[e < 0].mean()), "mean_over_size": float(e[e > 0].mean())})
    under = pd.DataFrame(under)
    # how often all four distance approaches miss on the same side by >15 points
    dist_cols = [a for a in approaches if not a.startswith("6")]
    all_under = int(((df[dist_cols].sub(df["grade"], axis=0)) < -15).all(axis=1).sum())
    all_over = int(((df[dist_cols].sub(df["grade"], axis=0)) > 15).all(axis=1).sum())

    parts = [
        "# Error analysis (generated by experiments/error_analysis.py)\n",
        "Out-of-fold predictions on the fold split; bias = mean(prediction - grade).\n",
        "## 1. Error by slice: Approach 6 vs training-mean baseline\n",
        md(sl, ["slice", "value", "n", "mean_grade", "six_rmse", "six_bias", "mean_rmse", "mean_bias"]), "",
        "## 2. q and r identical (after whitespace/case normalization)\n",
        md(same.assign(note=same["explanation"].str.replace(r"\s+", " ", regex=True).str[-140:]),
           ["id", "question", "grade", SIX, "err", "note"], 1), "",
        "## 3. Student query does not parse (token-Levenshtein fallback)\n",
        md(bad, ["id", "question", "grade", SIX, "err"], 1), "",
        f"RMSE on these rows: {np.sqrt((bad['err'] ** 2).mean()):.2f} (n={len(bad)}).\n",
        f"## 4. The {N_LARGEST} largest Approach 6 errors\n",
        "explanation_model: the fold model's base value and its three largest feature contributions "
        "(points).\n",
        md(big, ["id", "question", "grade", SIX, "err", "explanation_model"], 1), "",
        "TA notes and queries for these rows: results/report/largest_errors.csv\n",
        "## 5. Under- and over-prediction\n",
        md(under, ["approach", "under", "over", "under_by_>20", "over_by_>20", "mean_under_size",
                   "mean_over_size"], 1), "",
        f"Rows where all four distance approaches are >15 below the grade: {all_under}; >15 above: {all_over}.\n",
    ]
    (OUT / "errors.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()
