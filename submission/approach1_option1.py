"""Approach 1, Option A: library-provided AST edit distance (sqlglot.diff edit count).

Loads the model fitted by experiments/train_all.py; model details, the
distance-to-grade map and the parse-failure fallback are documented in
pair_models.py / open_model.py.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import joblib  # noqa: E402

import open_model  # noqa: E402,F401  (needed to unpickle the model)
import pair_models  # noqa: E402,F401


def load_model(weights_dir, config, assets):
    path = Path(weights_dir) / "approach1_option1.joblib" if weights_dir else None
    if path is None or not path.is_file():
        path = HERE / "weights" / "approach1_option1.joblib"
    return joblib.load(path)
