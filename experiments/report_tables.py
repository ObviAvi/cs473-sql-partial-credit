"""Every table in the report, from one script.

RQ1  all submitted approaches and the constant baselines: 5-fold CV on both
     splits (fold: question rows spread across folds; gfold: whole questions
     held out), plus the hidden-test (leaderboard) numbers from Gradescope.
RQ2  Approach 1 Option A (sqlglot.diff edit count) vs Option B (IDF-weighted
     edits), with each option's best setting per design choice.
RQ3  Approach 6 design choices, each varied with everything else fixed at the
     submitted configuration (results/open_best.json):
       a) learner: ridge / random forest / extra trees / gradient boosting
       b) feature groups: drop one / add one
       c) the zero-shot LLM grade as an extra feature (archived results of
          commit 67e17d9, results/archive/llm_grid_67e17d9.csv; not rerun,
          as it needs ~150 paid API calls per model)
       d) forest seed (noise floor for comparing the rows above)
     Every rerun row also gets leave-one-homework-out RMSE (shift_eval.loho).

All CV numbers are recomputed here with the committed code and the fixed folds
in splits.csv. Outputs: results/report/*.csv and results/report/tables.md.
Also writes the out-of-fold predictions of every approach (results/report/
oof_predictions.csv) for the error analysis.

Usage: .part2-venv/bin/python experiments/report_tables.py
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
from pair_models import ASTEdit, IDFEdit, TextEdit, TfidfSim  # noqa: E402
from shift_eval import loho  # noqa: E402

OUT = harness.RESULTS / "report"

# Hidden-test results of the final Gradescope submission (forest Approach 6),
# copied from the Gradescope output on 2026-12-07. The leaderboard shows RMSE;
# MAE and Pearson come from the result details. Under/over counts are not given.
LEADERBOARD = {
    "1A: AST edit distance": (21.836398, 16.506267, 0.309056),
    "1B: IDF-weighted AST edits": (22.267193, 16.727553, 0.277232),
    "2: Text edit distance": (21.471667, 15.994605, 0.359095),
    "3: TF-IDF similarity": (20.793820, 15.146711, 0.406093),
    "6: Random forest (open)": (17.667968, 13.420405, 0.727680),
}
# Earlier Approach 6 submissions (leaderboard RMSE), from the development
# session's records; see the report's submission history.
LB_HISTORY = {"ridge (submission 1)": 18.725573, "forest + LLM grade (submission 3)": 18.201413,
              "forest (submissions 2 and final)": 17.667968}

APPROACHES = {  # label -> (class, best-results file)
    "1A: AST edit distance": (ASTEdit, "ast_edit"),
    "1B: IDF-weighted AST edits": (IDFEdit, "idf_edit"),
    "2: Text edit distance": (TextEdit, "text_edit"),
    "3: TF-IDF similarity": (TfidfSim, "tfidf_sim"),
}


def best_cfg(name: str) -> dict:
    return json.loads((harness.RESULTS / f"{name}_best.json").read_text())["config"]


def model_fp(cls, cfg):
    def fp(tr, va):
        return cls(cfg).fit(harness.rows_of(tr), tr["grade"]).predict_scores(harness.rows_of(va))
    return fp


def constant(stat):
    return lambda tr, va: np.full(len(va), float(getattr(tr["grade"], stat)()))


def evaluate(fp, df, with_loho=False) -> tuple[dict, np.ndarray]:
    """Fold and gfold CV (+ optional leave-one-homework-out); returns the
    summary row and the fold-split out-of-fold predictions."""
    a = harness.cross_validate(fp, df, verbose=False)
    g = harness.cross_validate(fp, df, split="gfold", verbose=False)
    row = {
        "fold_rmse": a["fold_rmse_mean"], "fold_rmse_sd": a["fold_rmse_std"],
        "oof_rmse": a["oof_rmse"], "oof_mae": a["oof_mae"], "oof_pearson": a["oof_pearson"],
        "under": a["oof_under"], "over": a["oof_over"],
        "gfold_rmse": g["fold_rmse_mean"], "gfold_mae": g["oof_mae"], "gfold_pearson": g["oof_pearson"],
        "select_rmse": (a["fold_rmse_mean"] + g["fold_rmse_mean"]) / 2,
    }
    if with_loho:
        row["loho_rmse"] = loho(fp, df)["loho_rmse"]
    return row, a["oof_preds"]


# ---------------------------------------------------------------- RQ1

def rq1(df):
    rows, oof = [], {"id": df["id"], "question": df["question"], "grade": df["grade"]}
    for label, stat in (("Baseline: training mean", "mean"), ("Baseline: training median", "median")):
        r, p = evaluate(constant(stat), df, with_loho=True)
        rows.append({"approach": label, **r})
    for label, (cls, name) in APPROACHES.items():
        r, p = evaluate(model_fp(cls, best_cfg(name)), df, with_loho=True)
        rows.append({"approach": label, **r})
        oof[label] = p
    six = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    r, p = evaluate(model_fp(OpenModel, six), df, with_loho=True)
    rows.append({"approach": "6: Random forest (open)", **r})
    oof["6: Random forest (open)"] = p
    t = pd.DataFrame(rows)
    for i, col in enumerate(("test_rmse", "test_mae", "test_pearson")):
        t[col] = t["approach"].map(lambda a: LEADERBOARD.get(a, (np.nan,) * 3)[i])
    pd.DataFrame(oof).to_csv(OUT / "oof_predictions.csv", index=False)
    return t


def best_settings():
    """Selected setting of each approach (the handout asks for at least the top 2)."""
    out = {label: best_cfg(name) for label, (_, name) in APPROACHES.items()}
    six = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    out["6: Random forest (open)"] = {k: six[k] for k in ("groups", "model", "n_trees", "min_leaf",
                                                         "max_features", "seed")}
    return out


# ---------------------------------------------------------------- RQ2

def rq2():
    """Best fold RMSE of 1A and 1B per value of each design choice, from the
    tune.py grids (same folds); the overall bests are the RQ1 rows."""
    rows = []
    for label, name, choices in (("1A", "ast_edit", ["move_weight", "norm", "map", "transform"]),
                                 ("1B", "idf_edit", ["label", "norm", "map", "transform"])):
        g = pd.read_csv(harness.RESULTS / f"{name}_grid.csv")
        g["map+transform"] = g["map"] + "/" + g["transform"]
        for ch in [c for c in choices if c not in ("map", "transform")] + ["map+transform"]:
            for val, sub in g.groupby(ch):
                b = sub.loc[sub["fold_rmse_mean"].idxmin()]
                rows.append({"option": label, "choice": ch, "value": val,
                             "best_fold_rmse": b["fold_rmse_mean"], "oof_mae": b["oof_mae"],
                             "oof_pearson": b["oof_pearson"]})
    return pd.DataFrame(rows)


def rq2_paired(oof: pd.DataFrame):
    """Row-level comparison of 1A and 1B out-of-fold errors."""
    ea = (oof["1A: AST edit distance"] - oof["grade"]).abs()
    eb = (oof["1B: IDF-weighted AST edits"] - oof["grade"]).abs()
    return {"1A closer": int((ea < eb).sum()), "1B closer": int((eb < ea).sum()),
            "tie": int((ea == eb).sum()),
            "corr(1A, 1B predictions)": float(np.corrcoef(oof["1A: AST edit distance"],
                                                          oof["1B: IDF-weighted AST edits"])[0, 1])}


# ---------------------------------------------------------------- RQ3

class AltLearner(OpenModel):
    """OpenModel with the forest swapped for another sklearn regressor fitted
    on exactly the same features (cfg["learner"]: "et" or "gb")."""

    def fit(self, rows, grades):
        super().fit(rows, grades)  # builds the distance models, scaler and fallback
        from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
        X, ok = self._features(rows)
        y = np.asarray(grades, dtype=float)[ok]
        if self.cfg["learner"] == "et":
            est = ExtraTreesRegressor(n_estimators=self.cfg["n_trees"], min_samples_leaf=self.cfg["min_leaf"],
                                      max_features=self.cfg["max_features"], random_state=0, n_jobs=1)
        else:
            est = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                                            subsample=0.8, min_samples_leaf=self.cfg["min_leaf"],
                                            random_state=0)
        self.rf_ = est.fit(X[ok], y)
        return self


def rq3(df):
    six = json.loads((harness.RESULTS / "open_best.json").read_text())["config"]
    groups = six["groups"]
    # ridge on the same feature set: alpha selected in open_grid.csv by the same criterion
    grid = pd.read_csv(harness.RESULTS / "open_grid.csv")
    rg = grid[(grid["model"] == "ridge") & (grid["feature_set"] == "dist+missing+clause_ins_rem+size")]
    alpha = float(rg.loc[rg["select_rmse"].idxmin(), "alpha"])
    variants = [
        ("a) learner", "random forest (submitted)", OpenModel, six),
        ("a) learner", f"ridge (alpha={alpha:g})", OpenModel, {**six, "model": "ridge", "alpha": alpha}),
        ("a) learner", "extra trees", AltLearner, {**six, "learner": "et"}),
        ("a) learner", "gradient boosting", AltLearner, {**six, "learner": "gb"}),
    ]
    for g in groups:
        variants.append(("b) features", f"without {g}", OpenModel, {**six, "groups": [x for x in groups if x != g]}))
    for g in ("clause_any", "clause_n", "missing_idf", "db", "qprior"):
        variants.append(("b) features", f"with {g}", OpenModel, {**six, "groups": groups + [g]}))
    for s in (1, 2, 3, 4):
        variants.append(("d) seed", f"forest seed {s}", OpenModel, {**six, "seed": s}))
    rows = []
    for choice, name, cls, cfg in variants:
        r, _ = evaluate(model_fp(cls, cfg), df, with_loho=True)
        rows.append({"choice": choice, "variant": name, **r})
        print(f"  {choice:<12} {name:<32} fold {r['fold_rmse']:.3f} gfold {r['gfold_rmse']:.3f}", flush=True)
    t = pd.DataFrame(rows)
    seeds = t[t["variant"].str.startswith("forest seed") | (t["variant"] == "random forest (submitted)")]
    noise = {"seed_sd_select_rmse": float(seeds["select_rmse"].std()),
             "seed_range_select_rmse": float(seeds["select_rmse"].max() - seeds["select_rmse"].min())}
    return t, noise


def rq3_llm():
    """c) LLM grade as a feature (archived CV from commit 67e17d9, same folds)."""
    g = pd.read_csv(harness.RESULTS / "archive" / "llm_grid_67e17d9.csv")
    keep = ["forest without LLM",
            "gpt-oss:120b+qwen3.8:27b: hybrid forest leaf=2 mf=0.33",
            "gpt-oss:120b: hybrid forest leaf=2 mf=0.33",
            "qwen3.8:27b: hybrid forest leaf=2 mf=0.33",
            "qwen3.8:27b: LLM grade, linear calibration",
            "gpt-oss:120b+qwen3.8:27b: LLM grade, linear calibration",
            "gpt-oss:120b: LLM grade, linear calibration"]
    t = g.set_index("name").loc[keep].reset_index()
    t["test_rmse"] = t["name"].map({"forest without LLM": LB_HISTORY["forest (submissions 2 and final)"],
                                    "gpt-oss:120b+qwen3.8:27b: hybrid forest leaf=2 mf=0.33":
                                        LB_HISTORY["forest + LLM grade (submission 3)"]})
    return t


# ---------------------------------------------------------------- output

def md(t: pd.DataFrame, cols: list[str], digits: int = 2) -> str:
    t = t[cols].copy()
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in t.to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = harness.load_data()
    print("RQ1 ...", flush=True)
    t1 = rq1(df)
    t1.to_csv(OUT / "rq1.csv", index=False)
    oof = pd.read_csv(OUT / "oof_predictions.csv", dtype={"id": str})
    t2, paired = rq2(), rq2_paired(oof)
    t2.to_csv(OUT / "rq2_choices.csv", index=False)
    print("RQ3 ...", flush=True)
    t3, noise = rq3(df)
    t3.to_csv(OUT / "rq3.csv", index=False)
    t3c = rq3_llm()
    t3c.to_csv(OUT / "rq3_llm.csv", index=False)

    rq1_cols = ["approach", "fold_rmse", "fold_rmse_sd", "oof_mae", "oof_pearson", "under", "over",
                "gfold_rmse", "loho_rmse", "test_rmse", "test_mae", "test_pearson"]
    rq3_cols = ["choice", "variant", "fold_rmse", "gfold_rmse", "select_rmse", "loho_rmse",
                "oof_mae", "oof_pearson", "under", "over"]
    parts = [
        "# Report tables (generated by experiments/report_tables.py)\n",
        "CV = 5-fold on the fixed folds in experiments/splits.csv. fold: each question's rows spread "
        "across folds; gfold: whole questions held out; loho: leave one homework out (mean of 4). "
        "MAE, Pearson and under/over are pooled out-of-fold on the fold split. test = hidden test set "
        "(Gradescope, final submission).\n",
        "## RQ1: all approaches\n", md(t1, rq1_cols), "",
        "### Selected settings\n", "```json\n" + json.dumps(best_settings(), indent=2) + "\n```\n",
        "## RQ2: Option A vs Option B\n",
        md(t1[t1["approach"].str.startswith("1")], rq1_cols), "",
        "Out-of-fold, row by row: " + json.dumps(paired) + "\n",
        "### Best fold RMSE per design choice\n",
        md(t2, ["option", "choice", "value", "best_fold_rmse", "oof_mae", "oof_pearson"]), "",
        "## RQ3: Approach 6 design choices (everything else as submitted)\n",
        md(t3, rq3_cols), "",
        f"Seed noise (5 seeds, mean of fold and gfold RMSE): sd {noise['seed_sd_select_rmse']:.3f}, "
        f"range {noise['seed_range_select_rmse']:.3f}.\n",
        "### c) zero-shot LLM grade as a feature (archived, commit 67e17d9)\n",
        md(t3c, ["name", "fold_rmse_mean", "gfold_rmse_mean", "oof_mae", "oof_pearson", "test_rmse"]), "",
        "### Approach 6 submissions on the hidden test set\n",
        "\n".join(f"- {k}: RMSE {v:.2f}" for k, v in LB_HISTORY.items()) + "\n",
    ]
    (OUT / "tables.md").write_text("\n".join(parts))
    (OUT / "rq3_noise.json").write_text(json.dumps(noise, indent=2))
    print(f"\nwrote {OUT / 'tables.md'}")


if __name__ == "__main__":
    main()
