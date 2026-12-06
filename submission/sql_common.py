"""SQL parsing, tokenisation and score calibration shared by every approach.

Used unchanged at training time (experiments/) and at grading time, so the
preprocessing is identical in both.
"""
from __future__ import annotations

from functools import lru_cache
import logging
import re

import numpy as np

import sqlglot
from sqlglot import exp

DIALECT = "sqlite"  # both course databases are SQLite
logging.getLogger("sqlglot").setLevel(logging.ERROR)

_INVISIBLE = re.compile("[​‌‍⁠﻿]")
_FALLBACK_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`|\d+(?:\.\d+)?|\w+|<=|>=|<>|!=|\|\||\S")


def clean(sql: str) -> str:
    """Drop invisible characters, surrounding whitespace and trailing semicolons."""
    s = _INVISIBLE.sub("", str(sql or "")).strip()
    return s.rstrip(";").strip()


def parse(sql: str):
    """First statement's AST, or None if sqlglot cannot parse the query."""
    try:
        trees = [t for t in sqlglot.parse(clean(sql), read=DIALECT) if t is not None]
    except Exception:
        return None
    return trees[0] if trees else None


# ---------------------------------------------------------------- tokens

def tokens(sql: str, mask_literals: bool = False) -> list[str]:
    """SQL tokens, lower-cased. Identifier quotes ("x", `x`) are dropped by the
    tokenizer, so quoting style does not count as a difference. With
    mask_literals, strings become <str> and numbers <num>.
    Falls back to a regex tokenizer if sqlglot's tokenizer fails."""
    return list(_tokens(str(sql or ""), mask_literals))


@lru_cache(maxsize=20_000)
def _tokens(sql: str, mask_literals: bool) -> tuple[str, ...]:
    s = clean(sql)
    try:
        out = []
        for t in sqlglot.tokenize(s, read=DIALECT):
            kind = t.token_type.name
            if mask_literals and kind == "STRING":
                out.append("<str>")
            elif mask_literals and kind == "NUMBER":
                out.append("<num>")
            else:
                out.append(t.text.lower())
        return tuple(out)
    except Exception:
        toks = [t.lower() for t in _FALLBACK_TOKEN.findall(s)]
        if mask_literals:
            toks = ["<str>" if t.startswith("'") else "<num>" if t[0].isdigit() else t for t in toks]
        return tuple(toks)


# ---------------------------------------------------------------- AST nodes

def nodes(tree) -> list:
    return list(tree.walk()) if tree is not None else []


def node_label(node, mode: str = "ident") -> str:
    """Label of one AST node: its type, plus (mode="ident") the name or value of
    leaf-like nodes, e.g. Column:order_dow, Table:order, Literal:0."""
    kind = type(node).__name__
    if mode == "type":
        return kind
    if isinstance(node, (exp.Identifier, exp.Literal)):
        return f"{kind}:{str(node.this).lower()}"
    if isinstance(node, (exp.Column, exp.Table)):
        return f"{kind}:{node.name.lower()}"
    if isinstance(node, exp.Anonymous):
        return f"{kind}:{str(node.this).lower()}"
    return kind


# clause of a node = the argument of the nearest enclosing SELECT/set operation
CLAUSES = ("select", "from", "join", "where", "group", "having", "order", "limit",
           "distinct", "with", "setop", "other")
_ARG_TO_CLAUSE = {"expressions": "select", "from": "from", "joins": "join", "where": "where",
                  "group": "group", "having": "having", "order": "order", "limit": "limit",
                  "offset": "limit", "distinct": "distinct", "with": "with"}


def clause_of(node) -> str:
    cur = node
    while cur is not None and cur.parent is not None:
        if isinstance(cur.parent, exp.Select):
            return _ARG_TO_CLAUSE.get(cur.arg_key, "other")
        if isinstance(cur.parent, (exp.Union, exp.Intersect, exp.Except)):
            return "setop"
        cur = cur.parent
    return "setop" if isinstance(node, (exp.Union, exp.Intersect, exp.Except)) else "other"


# ---------------------------------------------------------------- calibration

class GradeMap:
    """Maps one distance/similarity value per pair to a grade in [0, 100].

    kind="linear":   least-squares line on transform(x)
    kind="isotonic": monotone step function on transform(x)
    transform:       "raw", "log1p" (distances) or "sqrt"
    Fitted on training data only; the output is always clipped to [0, 100].
    """

    def __init__(self, kind: str = "linear", transform: str = "raw"):
        self.kind, self.transform = kind, transform

    def _t(self, x):
        x = np.asarray(x, dtype=float)
        if self.transform == "log1p":
            return np.log1p(np.clip(x, 0, None))
        if self.transform == "sqrt":
            return np.sqrt(np.clip(x, 0, None))
        return x

    def fit(self, x, y):
        x, y = self._t(x), np.asarray(y, dtype=float)
        self.mean_ = float(y.mean())
        if self.kind == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.iso_ = IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(x, y)
        else:
            if np.ptp(x) > 0:
                self.slope_, self.intercept_ = (float(v) for v in np.polyfit(x, y, 1))
            else:
                self.slope_, self.intercept_ = 0.0, self.mean_
        return self

    def predict(self, x) -> np.ndarray:
        x = self._t(x)
        p = self.iso_.predict(x) if self.kind == "isotonic" else self.intercept_ + self.slope_ * x
        return clip_scores(p)


def clip_scores(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.clip(np.where(np.isfinite(p), p, 50.0), 0.0, 100.0)


def as_predictions(rows, scores) -> list[dict]:
    """Grader output: one {id, score} per row, plain Python floats in [0, 100]."""
    return [{"id": str(r["id"]), "score": float(s)} for r, s in zip(rows, clip_scores(scores))]
