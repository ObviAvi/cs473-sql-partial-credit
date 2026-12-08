"""RQ1 robustness: can a student raise the predicted grade by padding queries?

A student writes q in the exam and the repair r afterwards. Padding both with
the same harmless filler keeps r correct but changes every size-based
quantity. Two paddings, applied to the outermost SELECT of q and r alike:
  tautology  k extra "AND 1 = 1" conjuncts in WHERE (k = 1, 3, 10)
  columns    k extra literal columns in the SELECT list ("1 AS pad_i")
             (changes the result set, so a real repair would fail; shown only
             as an upper bound on what padding can do)
For every training pair where q and r parse, the submitted models (from
submission/weights/) grade the original and the padded pair; we report the
mean change in predicted grade and the share of pairs whose grade rose.

Output: results/report/manipulation.csv and .md
Usage: .part2-venv/bin/python experiments/manipulation.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sqlglot import exp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "submission"))
import harness  # noqa: E402
import open_model  # noqa: E402,F401
from report_tables import md  # noqa: E402
from sql_common import DIALECT, parse  # noqa: E402

MODELS = {"1A": "approach1_option1", "1B": "approach1_option2", "2": "approach2",
          "3": "approach3", "6": "approach6"}


def outer_select(tree):
    return tree if isinstance(tree, exp.Select) else tree.find(exp.Select)


def pad(sql: str, kind: str, k: int) -> str | None:
    t = parse(sql)
    s = outer_select(t) if t is not None else None
    if s is None:
        return None
    if kind == "tautology":
        cond = " AND ".join(["1 = 1"] * k)
        s.where(cond, append=True, copy=False, dialect=DIALECT)
    else:
        s.select(*[f"1 AS pad_{i}" for i in range(k)], append=True, copy=False, dialect=DIALECT)
    return t.sql(dialect=DIALECT)


def main():
    df = harness.load_data()
    rows = harness.rows_of(df)
    models = {a: joblib.load(HERE.parent / "submission" / "weights" / f"{m}.joblib") for a, m in MODELS.items()}
    base = {a: m.predict_scores(rows) for a, m in models.items()}
    out = []
    for kind, ks in (("tautology", (1, 3, 10)), ("columns", (3, 10))):
        for k in ks:
            padded, idx = [], []
            for i, r in enumerate(rows):
                q2, r2 = pad(r["q"], kind, k), pad(r["r"], kind, k)
                if q2 and r2:
                    padded.append(dict(r, q=q2, r=r2, text=q2))
                    idx.append(i)
            for a, m in models.items():
                delta = m.predict_scores(padded) - base[a][idx]
                out.append({"padding": f"{kind} x{k}", "approach": a, "n": len(idx),
                            "mean_change": float(delta.mean()), "share_up": float((delta > 0.5).mean()),
                            "share_down": float((delta < -0.5).mean()), "max_up": float(delta.max())})
    t = pd.DataFrame(out)
    out_dir = harness.RESULTS / "report"
    t.to_csv(out_dir / "manipulation.csv", index=False)
    wide = t.pivot(index="padding", columns="approach", values="mean_change").reset_index()
    text = ("# Padding q and r with harmless filler: mean change in predicted grade\n\n"
            + md(wide, ["padding"] + list(MODELS), 1) + "\n\n## Detail\n\n"
            + md(t, ["padding", "approach", "n", "mean_change", "share_up", "share_down", "max_up"], 2) + "\n")
    (out_dir / "manipulation.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
