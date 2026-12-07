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
from open_model import OpenModel  # noqa: E402
from pair_models import ASTEdit, IDFEdit, TextEdit, TfidfSim  # noqa: E402

MODELS = {  # entrypoint -> (class, results file)
    "approach1_option1": (ASTEdit, "ast_edit"),
    "approach1_option2": (IDFEdit, "idf_edit"),
    "approach2": (TextEdit, "text_edit"),
    "approach3": (TfidfSim, "tfidf_sim"),
    "approach6": (OpenModel, "open"),
}



def main():
    df = harness.load_data()
    rows, y = harness.rows_of(df), df["grade"].to_numpy()
    (SUBMISSION / "weights").mkdir(exist_ok=True)
    for entry, (cls, res) in MODELS.items():
        cfg = json.loads((harness.RESULTS / f"{res}_best.json").read_text())["config"]
        model = cls(cfg).fit(rows, y)
        path = SUBMISSION / "weights" / f"{entry}.joblib"
        joblib.dump(model, path, compress=3)
        train_rmse = harness.metrics(y, model.predict_scores(rows))["rmse"]
        print(f"{entry:<20} {cls.__name__:<10} train RMSE {train_rmse:6.2f}  {path.stat().st_size / 1024:6.1f} KB")


if __name__ == "__main__":
    main()
