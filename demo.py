"""Demo: grade one student query against its repaired query and explain it.

Loads the trained models from submission/weights/ (no training at run time),
then prints
  * every approach's predicted grade and raw distance,
  * the sqlglot edit script (Approach 1A's distance), with the clause and the
    IDF cost (Approach 1B) of each edit,
  * Approach 6's grade as a base value plus per-feature contributions.

Usage:
  python demo.py                              # built-in example (handout's gpa > 3.0)
  python demo.py --q "SELECT ..." --r "SELECT ..."
  python demo.py --id 50                      # a training row, with its TA grade
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import textwrap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "submission"))

import joblib  # noqa: E402

import open_model  # noqa: E402,F401  (needed to unpickle the models)
from pair_models import edit_nodes, parsed_pair  # noqa: E402
from sql_common import clause_of  # noqa: E402

WEIGHTS = ROOT / "submission" / "weights"
APPROACHES = [
    ("approach1_option1", "1A  AST edit distance"),
    ("approach1_option2", "1B  IDF-weighted AST edits"),
    ("approach2", "2   Text edit distance"),
    ("approach3", "3   TF-IDF similarity"),
    ("approach6", "6   Random forest (open)"),
]
EXAMPLE = ("SELECT name FROM student WHERE gpa > 3.0",
           "SELECT name FROM student WHERE gpa >= 3.0")

FEATURE_TEXT = {
    "d_ast": "AST edit distance (1A)", "d_idf": "IDF-weighted edit distance (1B)",
    "d_text": "token edit distance (2)", "d_tfidf": "TF-IDF distance (3)",
    "tok_missing_frac": "share of repair tokens missing from student query",
    "tok_extra_frac": "share of student tokens not in the repair",
    "ins_frac": "inserted AST nodes / repair size", "rem_frac": "removed AST nodes / student size",
    "size_q": "student query size", "size_r": "repaired query size",
    "n_clauses_changed": "number of clauses changed",
}


def feature_text(name: str) -> str:
    if name in FEATURE_TEXT:
        return FEATURE_TEXT[name]
    kind, clause = name.split("_", 1)
    return {"ins": "something inserted in", "rem": "something removed from"}.get(kind, kind) + \
        f" {clause.upper()}"


def short(node, n: int = 50) -> str:
    s = " ".join(node.sql(dialect="sqlite").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def load_models():
    return {key: joblib.load(WEIGHTS / f"{key}.joblib") for key, _ in APPROACHES}


def training_row(id_: str) -> dict:
    with open(ROOT / "training_data_Part2.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["id"] == id_:
                return r
    sys.exit(f"no training row with id {id_}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--q", help="student query")
    ap.add_argument("--r", help="repaired (correct) query")
    ap.add_argument("--id", help="use this training row instead")
    ap.add_argument("--top", type=int, default=6, help="feature contributions to show")
    a = ap.parse_args()

    truth = None
    if a.id:
        t = training_row(a.id)
        q, r, truth = t["q"], t["r"], t
    elif a.q and a.r:
        q, r = a.q, a.r
    else:
        q, r = EXAMPLE
    row = {"id": a.id or "demo", "q": q, "r": r, "text": q, "hw_num": "", "question_number": "",
           "question_prompt": "", "db_instance_path": ""}
    if truth:
        row.update({k: truth[k] for k in ("hw_num", "question_number", "question_prompt", "db_instance_path")})

    wrap = lambda s: textwrap.indent(textwrap.fill(" ".join(s.split()), 90), "    ")
    print("Student query (q):\n" + wrap(q))
    print("Repaired query (r):\n" + wrap(r))

    models = load_models()
    pair = parsed_pair(q, r)

    print("\nPredicted grades")
    for key, label in APPROACHES:
        m = models[key]
        score = float(m.predict_scores([row])[0])
        extra = ""
        if key != "approach6":
            d, ok = m.raw([row])
            extra = f"distance {d[0]:.3f}" if ok[0] else "unparseable: token edit fallback"
        print(f"  {label:<30} {score:6.1f}   {extra}")
    if truth:
        print(f"  {'TA grade':<30} {float(truth['manual_grade']):6.1f}   "
              "(training row: the saved models were fitted on it)")

    print("\nEdit script (sqlglot.diff, q -> r)")
    if pair is None:
        print("  q or r does not parse; the AST approaches use the token edit-distance fallback.")
    else:
        idf = models["approach1_option2"]
        edits = pair[2]
        if not edits:
            print("  no edits: the ASTs are identical")
        for e in edits:
            kind = type(e).__name__
            ns = edit_nodes(e)
            what = short(ns[0]) if len(ns) == 1 else f"{short(ns[0], 30)}  ->  {short(ns[1], 30)}"
            print(f"  {kind:<7} {clause_of(ns[0]).upper():<7} idf {idf.edit_cost(e):4.2f}  {what}")
        print(f"  {len(edits)} edits (1A counts each as 1)")

    six = models["approach6"].explain(row)
    print("\nApproach 6 explanation")
    if "fallback" in six:
        print(f"  {six['fallback']}: {six['score']:.1f}")
    else:
        c = sorted(six["contributions"].items(), key=lambda kv: -abs(kv[1]))
        print(f"  {'average training grade':<58} {six['intercept']:6.1f}")
        for name, v in c[: a.top]:
            print(f"  {feature_text(name):<58} {v:+6.1f}")
        rest = sum(v for _, v in c[a.top:])
        print(f"  {f'{len(c) - a.top} other features':<58} {rest:+6.1f}")
        print(f"  {'= predicted grade (clipped to 0-100)':<58} {six['score']:6.1f}")
    if truth and truth.get("manual_explanation"):
        print("\nTA explanation\n" + textwrap.indent(truth["manual_explanation"].strip(), "  "))


if __name__ == "__main__":
    main()
