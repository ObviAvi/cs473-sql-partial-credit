"""Approach 6 (open approach): random forest (or ridge) on AST, clause and text
features.

Features per (q, r) pair, grouped so RQ3 can compare feature sets:
  dist        sqrt of the four distances of Approaches 1A, 1B, 2 and 3
  clause_any  1 if the sqlglot edit script touches that clause (SELECT list,
              FROM, JOIN, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT, DISTINCT,
              WITH, set operation, other = the query structure itself)
  clause_n    log(1 + number of edits) per clause
  size        log(1 + AST nodes) of q and r, number of clauses changed
  db          1 for the spy database, 0 otherwise
  missing     fraction of r's tokens / AST nodes absent from q, and the reverse
  clause_ins_rem  1 if an Insert / Remove edit falls in that clause

cfg["model"] "rf": random forest; "ridge": ridge on standardised features.
Predictions are clipped to [0, 100]. Every feature is a named quantity, so
explain() gives a grade as a base value plus per-feature contributions (ridge
terms, or for the forest the node-mean changes along each tree's path).

Fallback: if q or r cannot be parsed, the pair is graded by the token
Levenshtein model (pair_models.FALLBACK_CFG), as in Approach 1.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np

from pair_models import (ASTEdit, FALLBACK_CFG, IDFEdit, TextEdit, TfidfSim, edit_nodes,
                         parsed_pair)
from sql_common import CLAUSES, as_predictions, clause_of, nodes, tokens

FEATURE_GROUPS = {
    "dist": ["d_ast", "d_idf", "d_text", "d_tfidf"],
    "clause_any": [f"any_{c}" for c in CLAUSES],
    "clause_n": [f"n_{c}" for c in CLAUSES],
    "size": ["size_q", "size_r", "n_clauses_changed"],
    "db": ["db_spy"],
    # missing = in r but not in q (Insert edits, tokens only in r); extra = the reverse
    "missing": ["tok_missing_frac", "ins_frac", "tok_extra_frac", "rem_frac"],
    "clause_ins_rem": [f"ins_{c}" for c in CLAUSES] + [f"rem_{c}" for c in CLAUSES],
    # missing/extra token mass weighted by the training IDF of each token
    "missing_idf": ["idf_missing_frac", "idf_extra_frac"],
    # question difficulty: training mean grade of the same question, shrunk
    # toward its homework's mean (cfg["q_shrink"] pseudo-rows); unseen
    # questions get the homework mean, unseen homeworks the overall mean
    "qprior": ["q_prior", "q_seen"],
}


def _qkey(row) -> str:
    return f"{row.get('hw_num', '')}:{row.get('question_number', '')}"


def clause_counts(edits) -> Counter:
    """Edits per clause, located by the first node each edit touches."""
    return Counter(clause_of(edit_nodes(e)[0]) for e in edits)


class OpenModel:
    """cfg: groups (list of FEATURE_GROUPS keys), alpha, and the selected
    settings of the four distance models: ast, idf, text, tfidf (dicts)."""

    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        self.names = [n for g in cfg["groups"] for n in FEATURE_GROUPS[g]]

    # ------------------------------------------------------------ features
    def _features(self, rows) -> tuple[np.ndarray, np.ndarray]:
        need_dist = "dist" in self.cfg["groups"]
        if need_dist:
            d = {
                "d_ast": self.ast.raw(rows)[0],
                "d_idf": self.idf.raw(rows)[0],
                "d_text": self.text.raw(rows)[0],
                "d_tfidf": self.tfidf.raw(rows)[0],
            }
        X = np.zeros((len(rows), len(self.names)))
        ok = np.ones(len(rows), dtype=bool)
        for i, row in enumerate(rows):
            p = parsed_pair(row["q"], row["r"])
            if p is None:
                ok[i] = False
                continue
            qt, rt, edits = p
            cc = clause_counts(edits)
            ins = [e for e in edits if type(e).__name__ == "Insert"]
            rem = [e for e in edits if type(e).__name__ == "Remove"]
            ci, cr = clause_counts(ins), clause_counts(rem)
            tq, tr = Counter(tokens(row["q"])), Counter(tokens(row["r"]))
            f = {
                "size_q": math.log1p(len(nodes(qt))),
                "size_r": math.log1p(len(nodes(rt))),
                "n_clauses_changed": sum(cc[c] > 0 for c in CLAUSES),
                "db_spy": float("spy" in str(row.get("db_instance_path", "")).lower()),
                "tok_missing_frac": sum((tr - tq).values()) / max(1, sum(tr.values())),
                "tok_extra_frac": sum((tq - tr).values()) / max(1, sum(tq.values())),
                "ins_frac": len(ins) / len(nodes(rt)),
                "rem_frac": len(rem) / len(nodes(qt)),
                "idf_missing_frac": self._idf_mass(tr - tq) / max(1e-9, self._idf_mass(tr)),
                "idf_extra_frac": self._idf_mass(tq - tr) / max(1e-9, self._idf_mass(tq)),
            }
            if "qprior" in self.cfg["groups"]:
                f["q_prior"], f["q_seen"] = self._qprior(row)
            for c in CLAUSES:
                f[f"any_{c}"] = float(cc[c] > 0)
                f[f"n_{c}"] = math.log1p(cc[c])
                f[f"ins_{c}"] = float(ci[c] > 0)
                f[f"rem_{c}"] = float(cr[c] > 0)
            if need_dist:
                for k in d:
                    f[k] = math.sqrt(max(d[k][i], 0.0))
            X[i] = [f[n] for n in self.names]
        return X, ok

    def _fit_qprior(self, rows, y):
        self._q, self._hw = {}, {}
        for r, g in zip(rows, y):
            for table, key in ((self._q, _qkey(r)), (self._hw, str(r.get("hw_num", "")))):
                s, n = table.get(key, (0.0, 0))
                table[key] = (s + g, n + 1)
        self._gmean = float(np.mean(y))

    def _qprior(self, row) -> tuple[float, float]:
        """Shrunk question mean; a training row's own grade (row["_own"]) is
        left out so the feature never contains the target."""
        own = row.get("_own")
        drop = lambda sn: (sn[0] - own, sn[1] - 1) if own is not None else sn
        hs, hn = drop(self._hw.get(str(row.get("hw_num", "")), (0.0, 0)))
        hw_mean = hs / hn if hn > 0 else self._gmean
        qs, qn = drop(self._q.get(_qkey(row), (0.0, 0)))
        k = self.cfg.get("q_shrink", 2.0)
        return (qs + k * hw_mean) / (qn + k), float(qn > 0)

    def _idf_mass(self, counts: Counter) -> float:
        """Sum of count * idf over tokens; idf from the fitted TF-IDF vectorizer,
        unseen tokens get the maximum idf."""
        if not hasattr(self, "_tok_idf"):
            v = self.tfidf.vec
            self._tok_idf = {t: float(v.idf_[i]) for t, i in v.vocabulary_.items() if " " not in t}
            self._idf_max = float(v.idf_.max())
        return sum(c * self._tok_idf.get(t, self._idf_max) for t, c in counts.items())

    # ------------------------------------------------------------ fit / predict
    def fit(self, rows, grades):
        y = np.asarray(grades, dtype=float)
        qs, rs = [r["q"] for r in rows], [r["r"] for r in rows]
        self.ast = ASTEdit(self.cfg["ast"])
        self.idf = IDFEdit(self.cfg["idf"])
        self.idf._fit_repr(qs, rs)
        self.text = TextEdit(self.cfg["text"])
        self.tfidf = TfidfSim(self.cfg["tfidf"])
        self.tfidf._fit_repr(qs, rs)
        if "qprior" in self.cfg["groups"]:
            self._fit_qprior(rows, y)
            X, ok = self._features([dict(r, _own=g) for r, g in zip(rows, y)])
        else:
            X, ok = self._features(rows)
        self.mu_, self.sd_ = X[ok].mean(axis=0), X[ok].std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (X[ok] - self.mu_) / self.sd_
        self.intercept_ = float(y[ok].mean())
        if self.cfg.get("model", "ridge") == "rf":
            from sklearn.ensemble import RandomForestRegressor
            self.rf_ = RandomForestRegressor(
                n_estimators=self.cfg.get("n_trees", 500), min_samples_leaf=self.cfg["min_leaf"],
                max_features=self.cfg["max_features"], random_state=self.cfg.get("seed", 0),
                n_jobs=1).fit(X[ok], y[ok])
        else:
            a = self.cfg["alpha"]
            # ridge in closed form on standardised features, unpenalised intercept
            self.coef_ = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y[ok] - self.intercept_))
        self.fallback = TextEdit(FALLBACK_CFG).fit(rows, y)
        return self

    def _model_scores(self, X) -> np.ndarray:
        if hasattr(self, "rf_"):
            return self.rf_.predict(X)
        return self.intercept_ + ((X - self.mu_) / self.sd_) @ self.coef_

    def predict_scores(self, rows) -> np.ndarray:
        X, ok = self._features(rows)
        out = np.empty(len(rows))
        if ok.any():
            out[ok] = self._model_scores(X[ok])
        if not ok.all():
            out[~ok] = self.fallback.predict_scores([r for r, o in zip(rows, ok) if not o])
        return np.clip(out, 0.0, 100.0)

    def predict(self, rows, questions=None) -> list[dict]:
        return as_predictions(rows, self.predict_scores(rows))

    def explain(self, row) -> dict:
        """Prediction for one pair as intercept + per-feature contributions (points)."""
        X, ok = self._features([row])
        if not ok[0]:
            return {"fallback": "unparseable query: token edit distance model",
                    "score": float(self.fallback.predict_scores([row])[0])}
        if hasattr(self, "rf_"):
            base, contrib = self._tree_contributions(X[0])
        else:
            base, contrib = self.intercept_, ((X[0] - self.mu_) / self.sd_) * self.coef_
        return {"intercept": float(base),
                "contributions": dict(sorted(zip(self.names, contrib.round(2)), key=lambda kv: kv[1])),
                "score": float(np.clip(base + contrib.sum(), 0, 100))}

    def _tree_contributions(self, x: np.ndarray):
        """Forest prediction = mean training grade + sum of per-feature
        contributions: along each tree's decision path, the change in node mean
        at a split is credited to the split's feature (averaged over trees)."""
        base, contrib = 0.0, np.zeros(len(x))
        for est in self.rf_.estimators_:
            t = est.tree_
            node = 0
            base += t.value[0, 0, 0]
            while t.children_left[node] != -1:
                f = t.feature[node]
                child = t.children_left[node] if x[f] <= t.threshold[node] else t.children_right[node]
                contrib[f] += t.value[child, 0, 0] - t.value[node, 0, 0]
                node = child
        n = len(self.rf_.estimators_)
        return base / n, contrib / n

