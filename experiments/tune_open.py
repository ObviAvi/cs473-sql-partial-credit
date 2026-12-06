"""Approach 6 tuning and RQ3: feature sets x model (ridge / random forest).

The four distance models use the settings selected by tune.py
(results/<name>_best.json). Every configuration is scored by 5-fold CV on both
splits (fold: questions seen in training; gfold: whole questions held out);
everything (IDF, TF-IDF vocabulary, scaler, model) is fitted inside the
training folds. Selection: lowest mean of the two splits' fold-mean RMSE,
because the grader may use questions without training rows (instructions
section 3). RQ3 compares the feature sets and the two model types.

Outputs: results/open_grid.csv, results/open_best.json

Usage: .part2-venv/Scripts/python experiments/tune_open.py
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import harness  # noqa: E402
from open_model import OpenModel  # noqa: E402

FEATURE_SETS = {
    "dist": ["dist"],
    "clause_any": ["clause_any"],
    "clause_any+size": ["clause_any", "size"],
    "dist+clause_any": ["dist", "clause_any"],
    "dist+clause_any+size": ["dist", "clause_any", "size"],
    "dist+clause_any+clause_n+size": ["dist", "clause_any", "clause_n", "size"],
    "all (+db)": ["dist", "clause_any", "clause_n", "size", "db"],
    "missing": ["missing"],
    "missing+size": ["missing", "size"],
    "dist+missing+size": ["dist", "missing", "size"],
    "missing+clause_any+size": ["missing", "clause_any", "size"],
    "missing+clause_ins_rem+size": ["missing", "clause_ins_rem", "size"],
    "dist+missing+clause_any+size": ["dist", "missing", "clause_any", "size"],
    "dist+missing+clause_ins_rem+size": ["dist", "missing", "clause_ins_rem", "size"],
    "dist+missing+missing_idf+clause_ins_rem+size": ["dist", "missing", "missing_idf", "clause_ins_rem", "size"],
    "everything": ["dist", "missing", "clause_any", "clause_n", "clause_ins_rem", "size", "db"],
}
ALPHAS = [1, 3, 10, 30, 100, 300, 1000]
# random forest: fewer feature sets (the strongest ridge sets), small grid
RF_SETS = ["dist+missing+size", "missing+clause_ins_rem+size", "dist+missing+clause_ins_rem+size",
           "dist+missing+missing_idf+clause_ins_rem+size", "everything"]
RF_GRID = {"min_leaf": [2, 5, 10], "max_features": [0.2, 0.33, 0.6]}
N_TREES = 300


def sub_configs() -> dict:
    load = lambda n: json.loads((harness.RESULTS / f"{n}_best.json").read_text())["config"]
    return {"ast": load("ast_edit"), "idf": load("idf_edit"),
            "text": load("text_edit"), "tfidf": load("tfidf_sim")}


def fit_predict(cfg):
    def fp(tr, va):
        return OpenModel(cfg).fit(harness.rows_of(tr), tr["grade"]).predict_scores(harness.rows_of(va))
    return fp


def candidates(subs):
    for fs, groups in FEATURE_SETS.items():
        for a in ALPHAS:
            yield fs, {**subs, "groups": groups, "model": "ridge", "alpha": a}
    for fs in RF_SETS:
        for leaf, mf in itertools.product(RF_GRID["min_leaf"], RF_GRID["max_features"]):
            yield fs, {**subs, "groups": FEATURE_SETS[fs], "model": "rf", "min_leaf": leaf,
                       "max_features": mf, "n_trees": N_TREES, "seed": 0}


def main():
    df = harness.load_data()
    subs = sub_configs()
    rows = []
    for fs, cfg in candidates(subs):
        res = harness.cross_validate(fit_predict(cfg), df, "", verbose=False)
        gres = harness.cross_validate(fit_predict(cfg), df, "", split="gfold", verbose=False)
        params = {k: cfg.get(k) for k in ("model", "alpha", "min_leaf", "max_features")}
        rows.append({"feature_set": fs, **params,
                     **{k: v for k, v in res.items() if k not in ("oof_preds", "name", "fold_rmse", "split")},
                     "gfold_rmse_mean": gres["fold_rmse_mean"], "_cfg": json.dumps(cfg)})
    grid = pd.DataFrame(rows)
    grid["select_rmse"] = (grid["fold_rmse_mean"] + grid["gfold_rmse_mean"]) / 2
    grid = grid.sort_values("select_rmse").reset_index(drop=True)
    grid.drop(columns="_cfg").to_csv(harness.RESULTS / "open_grid.csv", index=False)

    cfg = json.loads(grid.loc[0, "_cfg"])
    res = harness.cross_validate(fit_predict(cfg), df, f"open best: {grid.loc[0, 'feature_set']} {cfg['model']}")
    gres = harness.cross_validate(fit_predict(cfg), df, "open best [gfold]", split="gfold")
    out = {"config": cfg, "feature_set": grid.loc[0, "feature_set"],
           **{k: v for k, v in res.items() if k not in ("oof_preds", "name")},
           "gfold_rmse_mean": gres["fold_rmse_mean"], "gfold_oof_rmse": gres["oof_rmse"]}
    (harness.RESULTS / "open_best.json").write_text(json.dumps(out, indent=2))

    print("\nRQ3: best setting per (model, feature set)")
    per = grid.loc[grid.groupby(["model", "feature_set"])["select_rmse"].idxmin()].sort_values("select_rmse")
    cols = ["model", "feature_set", "alpha", "min_leaf", "max_features", "select_rmse",
            "fold_rmse_mean", "gfold_rmse_mean", "oof_mae", "oof_pearson", "oof_under", "oof_over"]
    print(per[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
