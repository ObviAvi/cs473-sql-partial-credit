"""Approach 6 (open approach): random forest on AST, clause and text features,
plus a zero-shot LLM estimate where the GenAI API is available.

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
    path = Path(weights_dir) / "approach6.joblib" if weights_dir else None
    if path is None or not path.is_file():
        path = HERE / "weights" / "approach6.joblib"
    model = joblib.load(path)
    if isinstance(model, open_model.HybridModel):
        try:
            from credentials import API_KEY
        except ImportError:
            API_KEY = None
        model.attach(config, API_KEY)
    return model
