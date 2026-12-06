"""Fit every approach's selected configuration on all training rows and save
the artifacts the grader loads (submission/weights/<entrypoint>.joblib).

Selected configurations come from tune.py and tune_open.py (results/*_best.json).

Usage: .part2-venv/Scripts/python experiments/train_all.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib

HERE = Path(__file__).resolve().parent
SUBMISSION = HERE.parent / "submission"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SUBMISSION))
import harness  # noqa: E402
from open_model import HybridModel, OpenModel  # noqa: E402
from pair_models import ASTEdit, IDFEdit, TextEdit, TfidfSim  # noqa: E402

# LLM hybrid for approach 6 (results/open_llm_best.json). Off: it scored worse
# than the forest alone on the leaderboard despite a better CV.
USE_LLM = False

MODELS = {  # entrypoint -> (class, results file)
    "approach1_option1": (ASTEdit, "ast_edit"),
    "approach1_option2": (IDFEdit, "idf_edit"),
    "approach2": (TextEdit, "text_edit"),
    "approach3": (TfidfSim, "tfidf_sim"),
    "approach6": (OpenModel, "open"),
}


def hybrid(rows, y, without_llm):
    """Approach 6 with the LLM feature (results/open_llm_best.json): the forest
    with llm_grade is fitted on the training pairs the LLM graded."""
    from llm_eval import load_llm
    best = json.loads((harness.RESULTS / "open_llm_best.json").read_text())
    llm = load_llm(best["llm_model"])
    llm_rows = [dict(r, _llm=llm.get(r["id"], float("nan"))) for r in rows]
    has = [i for i, r in enumerate(llm_rows) if r["_llm"] == r["_llm"]]
    with_llm = OpenModel(best["config"]).fit([llm_rows[i] for i in has], y[has])
    return HybridModel(with_llm, without_llm, best["llm_model"])


def main():
    df = harness.load_data()
    rows, y = harness.rows_of(df), df["grade"].to_numpy()
    (SUBMISSION / "weights").mkdir(exist_ok=True)
    for entry, (cls, res) in MODELS.items():
        cfg = json.loads((harness.RESULTS / f"{res}_best.json").read_text())["config"]
        model = cls(cfg).fit(rows, y)
        if entry == "approach6" and USE_LLM:
            model = hybrid(rows, y, model)
        path = SUBMISSION / "weights" / f"{entry}.joblib"
        joblib.dump(model, path, compress=3)
        base = model.without_llm if isinstance(model, HybridModel) else model
        train_rmse = harness.metrics(y, base.predict_scores(rows))["rmse"]
        print(f"{entry:<20} {cls.__name__:<10} train RMSE {train_rmse:6.2f}  {path.stat().st_size / 1024:6.1f} KB")


if __name__ == "__main__":
    main()
