"""Approach 6 with the LLM feature: CV on the fixed folds using saved LLM grades.

Compares, on both splits (fold, gfold):
  * the raw zero-shot LLM grade and a linear calibration of it (references);
  * the selected forest without the LLM (results/open_best.json);
  * HybridModel: the same forest plus the llm_grade feature, falling back to
    the forest without it for pairs the LLM did not grade.
The LLM grades come from experiments/llm_eval.py (no training grades in the
prompt, so one grade per pair is valid for every fold).

Outputs: results/llm_grid.csv, results/open_llm_best.json

Usage: .part2-venv/Scripts/python experiments/tune_llm.py qwen3.8:27b gpt-oss:120b gpt-oss:120b+qwen3.8:27b
("a+b" = mean of the two models' grades)
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import harness  # noqa: E402
from llm_eval import load_llm  # noqa: E402
from open_model import HybridModel, OpenModel  # noqa: E402

RF_GRID = {"min_leaf": [2, 5], "max_features": [0.33, 0.6]}


def with_llm(rows, llm: dict):
    return [dict(r, _llm=llm.get(r["id"], np.nan)) for r in rows]


def hybrid_fp(base_cfg, llm_cfg, llm):
    def fp(tr, va):
        tr_rows, va_rows = with_llm(harness.rows_of(tr), llm), with_llm(harness.rows_of(va), llm)
        has = np.array([np.isfinite(r["_llm"]) for r in tr_rows])
        m = HybridModel(OpenModel(llm_cfg).fit([r for r, h in zip(tr_rows, has) if h], tr["grade"][has]),
                        OpenModel(base_cfg).fit(tr_rows, tr["grade"]), "")
        return m.predict_scores(va_rows, llm=[r["_llm"] for r in va_rows])
    return fp


def llm_linear_fp(llm):
    def fp(tr, va):
        x, y = tr["id"].map(llm).to_numpy(float), tr["grade"].to_numpy()
        ok = np.isfinite(x)
        b, a = np.polyfit(x[ok], y[ok], 1)
        xv = va["id"].map(llm).to_numpy(float)
        return np.clip(np.where(np.isfinite(xv), a + b * xv, y.mean()), 0, 100)
    return fp


def both(fp, df, name):
    a = harness.cross_validate(fp, df, name, verbose=False)
    g = harness.cross_validate(fp, df, name, split="gfold", verbose=False)
    return {"name": name, "fold_rmse_mean": a["fold_rmse_mean"], "gfold_rmse_mean": g["fold_rmse_mean"],
            "select_rmse": (a["fold_rmse_mean"] + g["fold_rmse_mean"]) / 2,
            **{k: a[k] for k in ("oof_mae", "oof_pearson", "oof_under", "oof_over")}}


def main():
    df = harness.load_data()
    base_cfg = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    rows = [both(lambda tr, va: OpenModel(base_cfg).fit(harness.rows_of(tr), tr["grade"])
                 .predict_scores(harness.rows_of(va)), df, "forest without LLM")]
    configs = {}
    for model in sys.argv[1:]:
        llm = load_llm(model)
        g = df["id"].map(llm).to_numpy(float)
        ok = np.isfinite(g)
        print(f"{model}: graded {ok.sum()}/{len(g)}, raw RMSE {harness.metrics(df['grade'][ok], g[ok])['rmse']:.2f}, "
              f"pearson {np.corrcoef(df['grade'][ok], g[ok])[0, 1]:+.3f}")
        rows.append(both(llm_linear_fp(llm), df, f"{model}: LLM grade, linear calibration"))
        for leaf, mf in itertools.product(RF_GRID["min_leaf"], RF_GRID["max_features"]):
            llm_cfg = {**base_cfg, "groups": base_cfg["groups"] + ["llm"], "min_leaf": leaf, "max_features": mf}
            name = f"{model}: hybrid forest leaf={leaf} mf={mf}"
            configs[name] = (model, llm_cfg)
            rows.append(both(hybrid_fp(base_cfg, llm_cfg, llm), df, name))
    grid = pd.DataFrame(rows).sort_values("select_rmse").reset_index(drop=True)
    grid.to_csv(harness.RESULTS / "llm_grid.csv", index=False)
    print(grid.round(3).to_string(index=False))

    best = next(n for n in grid["name"] if n in configs)
    model, llm_cfg = configs[best]
    out = {"llm_model": model, "config": llm_cfg, "base_config": base_cfg,
           **grid.loc[grid["name"] == best].iloc[0].to_dict()}
    (harness.RESULTS / "open_llm_best.json").write_text(json.dumps(out, indent=2))
    print("\nselected:", best)


if __name__ == "__main__":
    main()
