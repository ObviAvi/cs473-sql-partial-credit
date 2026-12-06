"""Distance-based partial-credit models: compare student query q with repair r.

Each model computes one raw distance per (q, r) pair and maps it to a grade
with a GradeMap fitted on training rows only:

  ASTEdit   Approach 1, Option A: number of edits in sqlglot.diff's edit script
  IDFEdit   Approach 1, Option B: edits weighted by the IDF of the AST nodes they touch
  TextEdit  Approach 2: Levenshtein distance on characters or SQL tokens
  TfidfSim  Approach 3: 1 - cosine similarity of SQL-token TF-IDF vectors

Documented fallback (instructions section 4): if q or r cannot be parsed, the
AST models grade the pair with a TextEdit model (normalised token Levenshtein)
fitted on the same training rows.
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

import numpy as np

from sql_common import (GradeMap, as_predictions, clean, node_label, nodes, parse, tokens)


class PairModel:
    """Base: subclasses implement _fit_repr(q_list, r_list) and raw(rows)."""

    uses_fallback = False

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)

    def _fit_repr(self, qs, rs):
        pass

    def raw(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """(distance per row, mask of rows where it is defined)."""
        raise NotImplementedError

    def fit(self, rows, grades):
        y = np.asarray(grades, dtype=float)
        self._fit_repr([r["q"] for r in rows], [r["r"] for r in rows])
        x, ok = self.raw(rows)
        self.map = GradeMap(self.cfg.get("map", "linear"), self.cfg.get("transform", "raw"))
        self.map.fit(x[ok], y[ok])
        self.mean_ = float(y.mean())
        # AST models always carry the fallback: an unparseable test query can
        # occur even if every training query parsed
        self.fallback = TextEdit(FALLBACK_CFG).fit(rows, y) if self.uses_fallback else None
        return self

    def predict_scores(self, rows) -> np.ndarray:
        x, ok = self.raw(rows)
        out = np.full(len(rows), self.mean_)
        if ok.any():
            out[ok] = self.map.predict(x[ok])
        if not ok.all():
            bad = [r for r, o in zip(rows, ok) if not o]
            out[~ok] = (self.fallback.predict_scores(bad) if self.fallback is not None
                        else self.mean_)
        return out

    def predict(self, rows, questions=None) -> list[dict]:
        """Grader interface: rows of {id, q, r, ...} -> [{id, score}]."""
        return as_predictions(rows, self.predict_scores(rows))


def _normalise(d: float, len_q: int, len_r: int, how: str) -> float:
    if how == "none":
        return d
    denom = {"r": len_r, "max": max(len_q, len_r), "sum": len_q + len_r}[how]
    return d / denom if denom > 0 else 0.0


# ---------------------------------------------------------------- Approach 2

class TextEdit(PairModel):
    """cfg: unit ("char" | "token"), norm ("none" | "r" | "max" | "sum"), map, transform."""

    def _seq(self, sql: str):
        if self.cfg["unit"] == "token":
            return tokens(sql)
        return " ".join(clean(sql).lower().split())

    def raw(self, rows):
        from rapidfuzz.distance import Levenshtein
        x = np.empty(len(rows))
        for i, row in enumerate(rows):
            a, b = self._seq(row["q"]), self._seq(row["r"])
            x[i] = _normalise(Levenshtein.distance(a, b), len(a), len(b), self.cfg["norm"])
        return x, np.ones(len(rows), dtype=bool)


FALLBACK_CFG = {"unit": "token", "norm": "max", "map": "linear", "transform": "raw"}


# ---------------------------------------------------------------- Approach 3

class SqlAnalyzer:
    """Picklable TfidfVectorizer analyzer: SQL tokens -> token n-grams."""

    def __init__(self, ngram_max: int = 1, mask_literals: bool = False):
        self.ngram_max, self.mask_literals = ngram_max, mask_literals

    def __call__(self, sql: str) -> list[str]:
        toks = tokens(sql, mask_literals=self.mask_literals)
        out = list(toks)
        for n in range(2, self.ngram_max + 1):
            out += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        return out


class TfidfSim(PairModel):
    """cfg: ngram_max, mask_literals, sublinear_tf, map, transform.

    The vectorizer (vocabulary + IDF) is fitted on the training queries, q and r
    of every training pair. Distance = 1 - cosine(tfidf(q), tfidf(r))."""

    def _fit_repr(self, qs, rs):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer=SqlAnalyzer(self.cfg["ngram_max"], self.cfg["mask_literals"]),
                                   sublinear_tf=self.cfg["sublinear_tf"], norm="l2", lowercase=False)
        self.vec.fit(list(qs) + list(rs))

    def raw(self, rows):
        Q = self.vec.transform([r["q"] for r in rows])
        R = self.vec.transform([r["r"] for r in rows])
        cos = np.asarray(Q.multiply(R).sum(axis=1)).ravel()
        return 1.0 - cos, np.ones(len(rows), dtype=bool)


# ---------------------------------------------------------------- Approach 1

EDIT_TYPES = ("Insert", "Remove", "Update", "Move")


def edit_script(q_tree, r_tree) -> list:
    """sqlglot.diff edit script without Keep entries."""
    from sqlglot.diff import diff
    return diff(q_tree, r_tree, delta_only=True)


def edit_nodes(edit) -> list:
    """AST nodes an edit touches (both sides for Update/Move)."""
    name = type(edit).__name__
    if name in ("Insert", "Remove"):
        return [edit.expression]
    return [edit.source, edit.target]


_PAIR_CACHE: dict = {}  # (q, r) -> (q AST, r AST, edits) or None; per process, never saved


def parsed_pair(q: str, r: str):
    """(q AST, r AST, edit script), or None if either query fails to parse or diff."""
    key = (q, r)
    if key not in _PAIR_CACHE:
        qt, rt = parse(q), parse(r)
        val = None
        if qt is not None and rt is not None:
            try:
                val = (qt, rt, edit_script(qt, rt))
            except Exception:
                val = None
        _PAIR_CACHE[key] = val
    return _PAIR_CACHE[key]


@lru_cache(maxsize=20_000)
def query_labels(sql: str, mode: str):
    """Labels of every AST node of one query (tuple), or None if unparseable."""
    t = parse(sql)
    return None if t is None else tuple(node_label(v, mode) for v in nodes(t))


class _ASTBase(PairModel):
    uses_fallback = True

    def _pair(self, q: str, r: str):
        return parsed_pair(q, r)


class ASTEdit(_ASTBase):
    """Option A. Distance = number of Insert/Remove/Update/Move edits in the
    sqlglot.diff edit script, each counting 1 except Move, which counts
    cfg["move_weight"] (sqlglot emits Moves for unchanged children of a changed
    node, e.g. `gpa > 3.0` -> `gpa >= 3.0` is Remove GT, Insert GTE and two
    Moves). Optionally divided by the AST size (norm: "none" | "r" | "max" |
    "sum", in nodes)."""

    def raw(self, rows):
        x, ok = np.zeros(len(rows)), np.ones(len(rows), dtype=bool)
        mw = self.cfg.get("move_weight", 1.0)
        for i, row in enumerate(rows):
            p = self._pair(row["q"], row["r"])
            if p is None:
                ok[i] = False
                continue
            qt, rt, edits = p
            d = sum(mw if type(e).__name__ == "Move" else 1.0 for e in edits)
            x[i] = _normalise(d, len(nodes(qt)), len(nodes(rt)), self.cfg["norm"])
        return x, ok


class IDFEdit(_ASTBase):
    """Option B. Each AST node label (node type, plus name/value for columns,
    tables, identifiers, literals and functions when label="ident") gets
    idf = log((N + 1) / (df + 1)) + 1, where df counts the training queries
    (q and r of every training pair) containing the label. Labels never seen in
    training get the maximum idf. An edit costs the idf of the node it touches
    (the mean over both nodes for Update/Move); distance = total cost, optionally
    divided by the idf mass of the query ASTs (norm)."""

    def _fit_repr(self, qs, rs):
        mode = self.cfg["label"]
        df, n = Counter(), 0
        for sql in list(qs) + list(rs):
            labels = query_labels(sql, mode)
            if labels is None:
                continue
            n += 1
            df.update(set(labels))
        self.idf = {lab: math.log((n + 1) / (c + 1)) + 1 for lab, c in df.items()}
        self.idf_max = math.log(n + 1) + 1

    def w(self, node) -> float:
        return self.idf.get(node_label(node, self.cfg["label"]), self.idf_max)

    def mass(self, sql: str) -> float:
        return sum(self.idf.get(lab, self.idf_max) for lab in query_labels(sql, self.cfg["label"]))

    def edit_cost(self, edit) -> float:
        ns = edit_nodes(edit)
        return sum(self.w(v) for v in ns) / len(ns)

    def raw(self, rows):
        x, ok = np.zeros(len(rows)), np.ones(len(rows), dtype=bool)
        for i, row in enumerate(rows):
            p = self._pair(row["q"], row["r"])
            if p is None:
                ok[i] = False
                continue
            cost = sum(self.edit_cost(e) for e in p[2])
            how = self.cfg["norm"]
            x[i] = cost if how == "none" else _normalise(cost, self.mass(row["q"]), self.mass(row["r"]), how)
        return x, ok
