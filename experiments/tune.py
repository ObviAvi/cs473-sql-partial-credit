"""Grid search for Approaches 1A, 1B, 2 and 3 on the fixed folds.

Every setting is scored by 5-fold CV through harness.cross_validate; the
vectorizer/IDF and the distance-to-grade map are fitted inside each training
fold. Selection: lowest mean fold RMSE (handout procedure).

Outputs per approach: results/<name>_grid.csv, results/<name>_best.json

Usage: .part2-venv/Scripts/python experiments/tune.py [ast_edit idf_edit text_edit tfidf_sim]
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
from pair_models import ASTEdit, IDFEdit, TextEdit, TfidfSim  # noqa: E402

# Isotonic maps are invariant to monotone transforms, so they only use "raw".
MAPS = [("linear", "raw"), ("linear", "log1p"), ("linear", "sqrt"), ("isotonic", "raw")]
NORMS = ["none", "r", "max", "sum"]

GRIDS = {
    "ast_edit": (ASTEdit, {"move_weight": [1.0, 0.0], "norm": NORMS, "map": MAPS}),
    "idf_edit": (IDFEdit, {"label": ["type", "ident"], "norm": NORMS, "map": MAPS}),
    "text_edit": (TextEdit, {"unit": ["char", "token"], "norm": NORMS, "map": MAPS}),
    "tfidf_sim": (TfidfSim, {"ngram_max": [1, 2, 3], "mask_literals": [False, True],
                             "sublinear_tf": [False, True], "map": MAPS}),
}


def configs(grid: dict):
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values))
        cfg["map"], cfg["transform"] = cfg.pop("map")
        yield cfg


def fit_predict(cls, cfg):
    def fp(tr, va):
        model = cls(cfg).fit(harness.rows_of(tr), tr["grade"])
        return model.predict_scores(harness.rows_of(va))
    return fp


def tune(name: str, df: pd.DataFrame) -> dict:
    cls, grid = GRIDS[name]
    rows = []
    for cfg in configs(grid):
        res = harness.cross_validate(fit_predict(cls, cfg), df, f"{name} {cfg}", verbose=False)
        rows.append({**cfg, **{k: v for k, v in res.items() if k not in ("oof_preds", "name", "fold_rmse")}})
    out = pd.DataFrame(rows).sort_values("fold_rmse_mean").reset_index(drop=True)
    out.to_csv(harness.RESULTS / f"{name}_grid.csv", index=False)
    best_cfg = {k: out.loc[0, k] for k in list(grid) if k != "map"}
    best_cfg.update(map=out.loc[0, "map"], transform=out.loc[0, "transform"])
    best_cfg = {k: (v.item() if hasattr(v, "item") else v) for k, v in best_cfg.items()}
    res = harness.cross_validate(fit_predict(cls, best_cfg), df, f"{name} best")
    gres = harness.cross_validate(fit_predict(cls, best_cfg), df, f"{name} best [gfold]", split="gfold")
    best = {"config": best_cfg,
            **{k: v for k, v in res.items() if k not in ("oof_preds", "name")},
            "gfold_rmse_mean": gres["fold_rmse_mean"], "gfold_oof_rmse": gres["oof_rmse"]}
    (harness.RESULTS / f"{name}_best.json").write_text(json.dumps(best, indent=2))
    print(out.head(8).drop(columns=["split", "seconds"], errors="ignore").round(3).to_string())
    return best


if __name__ == "__main__":
    harness.RESULTS.mkdir(exist_ok=True)
    data = harness.load_data()
    for n in sys.argv[1:] or list(GRIDS):
        print(f"\n=== {n}")
        tune(n, data)
