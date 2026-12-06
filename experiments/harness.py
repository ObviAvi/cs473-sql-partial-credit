"""Shared evaluation harness for every approach and experiment.

Mirrors the Gradescope scoring (submission-instructions.md section 10):
  * RMSE (primary) and MAE over all records with equal weight, Pearson r;
  * predictions are used raw; every approach clips to [0, 100] itself.
Also reports the handout's extra metrics: # under- and over-predictions.

Splits are fixed and stored in experiments/splits.csv so every approach and
setting is compared on the same folds (handout, "Fair experimental procedure"):
  fold    5 folds; each question's rows go to different folds, balancing fold
          size, grade level and database ("preserve coverage of questions and
          score levels").
  gfold   5 folds with whole questions held out (robustness check: the grader
          may use questions with no training examples).

Run `python experiments/harness.py` to (re)check the splits and print baselines.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "training_data_Part2.csv"
SPLITS_CSV = Path(__file__).resolve().parent / "splits.csv"
RESULTS = Path(__file__).resolve().parent / "results"

N_FOLDS = 5
SEED = 473
GRADE_BINS = [0, 50, 70, 85, 101]  # low / mid / high / top, roughly equal-sized


# ---------------------------------------------------------------- data

def load_data() -> pd.DataFrame:
    """Training rows in the grader's input format plus the target and splits.

    Columns: id, hw_num, question_number, question_prompt, q, r,
    db_instance_path, question ("hw:qn"), grade (float), explanation, fold, gfold.
    hw_num / question_number / id are strings, as predict() receives them.
    """
    d = pd.read_csv(DATA_CSV, dtype={"id": str, "hw_num": str, "question_number": str})
    df = pd.DataFrame({
        "id": d["id"],
        "hw_num": d["hw_num"],
        "question_number": d["question_number"],
        "question_prompt": d["question_prompt"].fillna(""),
        "q": d["q"].fillna(""),
        "r": d["r"].fillna(""),
        "db_instance_path": d["db_instance_path"].fillna(""),
        "grade": d["manual_grade"].astype(float),
        "explanation": d["manual_explanation"].fillna(""),
    })
    df["question"] = df["hw_num"] + ":" + df["question_number"]
    return df.merge(load_splits(df), on="id", how="left", validate="one_to_one")


def rows_of(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> grader-style input rows (no grade, no explanation)."""
    cols = ["id", "hw_num", "question_number", "question_prompt", "q", "r",
            "db_instance_path", "question"]
    rows = df[cols].to_dict("records")
    for r in rows:
        r["text"] = r["q"]
    return rows


# ---------------------------------------------------------------- splits

def _grade_bin(g: pd.Series) -> np.ndarray:
    return np.digitize(g.to_numpy(), GRADE_BINS[1:-1])


def make_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bins = _grade_bin(df["grade"])
    dbs = df["db_instance_path"].to_numpy()

    # fold: rows of one question go to different folds; greedy balance of
    # fold size, then grade bin, then database, random tie-break
    fold = np.full(len(df), -1)
    size = np.zeros(N_FOLDS)
    bin_count = np.zeros((N_FOLDS, len(GRADE_BINS) - 1))
    db_count = {db: np.zeros(N_FOLDS) for db in np.unique(dbs)}
    questions = df["question"].unique()
    for qid in rng.permutation(questions):
        idx = rng.permutation(np.flatnonzero(df["question"].to_numpy() == qid))
        used = set()
        for i in idx:
            free = [f for f in range(N_FOLDS) if f not in used] or list(range(N_FOLDS))
            key = lambda f: (size[f], bin_count[f, bins[i]], db_count[dbs[i]][f], rng.random())
            f = min(free, key=key)
            fold[i] = f
            used.add(f)
            size[f] += 1
            bin_count[f, bins[i]] += 1
            db_count[dbs[i]][f] += 1

    # gfold: whole questions per fold, balancing fold size then database
    gfold = np.full(len(df), -1)
    gsize = np.zeros(N_FOLDS)
    gdb = {db: np.zeros(N_FOLDS) for db in np.unique(dbs)}
    for qid in rng.permutation(questions):
        m = df["question"].to_numpy() == qid
        db = dbs[m][0]
        f = min(range(N_FOLDS), key=lambda f: (gsize[f], gdb[db][f], rng.random()))
        gfold[m] = f
        gsize[f] += m.sum()
        gdb[db][f] += m.sum()
    return pd.DataFrame({"id": df["id"], "fold": fold, "gfold": gfold})


def load_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Read the fixed splits, creating them on first use."""
    if not SPLITS_CSV.exists():
        make_splits(df).to_csv(SPLITS_CSV, index=False)
    s = pd.read_csv(SPLITS_CSV, dtype={"id": str})
    if set(s["id"]) != set(df["id"]) or len(s) != len(df):
        raise RuntimeError(f"{SPLITS_CSV} does not match the training data; delete it to regenerate.")
    return s


# ---------------------------------------------------------------- metrics

def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 and np.std(y) > 0 else float("nan")
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "pearson": pearson,
        "under": int((err < 0).sum()),
        "over": int((err > 0).sum()),
        "n": int(len(y)),
    }


# ---------------------------------------------------------------- CV runner

def cross_validate(fit_predict, df: pd.DataFrame | None = None, name: str = "",
                   split: str = "fold", verbose: bool = True) -> dict:
    """Run CV on the fixed folds.

    fit_predict(train_df, valid_df) -> array of predictions, one per valid_df row.
    Returns fold_rmse_mean / fold_rmse_std (selection criterion: fold mean, as
    in the handout's procedure), pooled out-of-fold metrics (oof_*), the
    per-database pooled RMSE, and the out-of-fold predictions.
    """
    df = load_data() if df is None else df
    t0 = time.time()
    oof = np.full(len(df), np.nan)
    fold_rmse = []
    for f in range(N_FOLDS):
        va = (df[split] == f).to_numpy()
        preds = np.asarray(fit_predict(df[~va].reset_index(drop=True),
                                       df[va].reset_index(drop=True)), dtype=float)
        if preds.shape != (va.sum(),) or not np.isfinite(preds).all():
            raise ValueError(f"fold {f}: fit_predict must return {va.sum()} finite predictions")
        if (preds < 0).any() or (preds > 100).any():
            raise ValueError(f"fold {f}: predictions outside [0, 100] (the grader rejects them)")
        oof[va] = preds
        fold_rmse.append(metrics(df.loc[va, "grade"], preds)["rmse"])
    res = {"name": name, "split": split,
           "fold_rmse_mean": float(np.mean(fold_rmse)), "fold_rmse_std": float(np.std(fold_rmse)),
           "fold_rmse": fold_rmse}
    res.update({f"oof_{k}": v for k, v in metrics(df["grade"], oof).items()})
    for db, g in df.groupby("db_instance_path"):
        res[f"rmse_{Path(db).stem}"] = metrics(g["grade"], oof[g.index])["rmse"]
    res["oof_preds"] = oof
    res["seconds"] = time.time() - t0
    if verbose:
        print(format_result(res))
    return res


def format_result(r: dict) -> str:
    return (f"{r['name']:<44} RMSE {r['fold_rmse_mean']:6.3f} ± {r['fold_rmse_std']:5.3f} | "
            f"oof RMSE {r['oof_rmse']:6.3f} MAE {r['oof_mae']:6.3f} r {r['oof_pearson']:+.3f} "
            f"under/over {r['oof_under']}/{r['oof_over']} [{r['seconds']:.1f}s]")


# ---------------------------------------------------------------- self-check

def constant(stat):
    def fp(tr, va):
        return np.full(len(va), float(getattr(tr["grade"], stat)()))
    return fp


def _check_splits(df: pd.DataFrame):
    print("fold sizes:", df.groupby("fold").size().to_dict())
    per_q = df.groupby("question")["fold"].nunique() == df.groupby("question").size()
    print("questions with all rows in distinct folds:", int(per_q.sum()), "of", len(per_q))
    print("grade bin x fold:\n", pd.crosstab(_grade_bin(df["grade"]), df["fold"]))
    print("db x fold:\n", pd.crosstab(df["db_instance_path"], df["fold"]))
    print("gfold sizes:", df.groupby("gfold").size().to_dict(),
          "| questions split across gfolds:", int((df.groupby("question")["gfold"].nunique() > 1).sum()))


if __name__ == "__main__":
    data = load_data()
    _check_splits(data)
    for split in ("fold", "gfold"):
        cross_validate(constant("mean"), data, f"baseline: training mean [{split}]", split)
        cross_validate(constant("median"), data, f"baseline: training median [{split}]", split)
