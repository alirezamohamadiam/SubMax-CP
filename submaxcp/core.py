"""SubMax-CP: sub-type-max conformal prediction for hierarchical alert triage.

A classifier predicts coarse labels (attack *families*), but coverage must hold for every
fine label (attack *sub-type*). SubMax-CP calibrates one split-conformal threshold per
sub-type on the score of its own family, gives each family the most permissive threshold
among its sub-types, and pools sub-types that are too rare to be calibrated on their own.
At run time only family probabilities are needed.

Guarantee (Theorem 1 of the paper): if calibration and test samples of a sub-type ``s`` are
exchangeable and ``s`` has at least ``n_min(alpha) = ceil((1 - alpha) / alpha)`` calibration
samples, then ``P(true family in C(X) | sub-type = s) >= 1 - alpha``.

This module re-implements the method used in ``experiments/run10_robustness.py``
(``q_submax(..., pooled=True)``) as a small, reusable API. ``tests/test_equivalence.py``
checks that both give identical thresholds.
"""
from __future__ import annotations

from typing import Dict, Hashable, Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "n_min",
    "conformal_quantile",
    "lac_scores",
    "aps_scores",
    "SubMaxCP",
    "FamilyMondrianCP",
    "coverage_report",
]

_EPS = 1e-9  # same inclusion tolerance as the experiment scripts


# ----------------------------------------------------------------------------- primitives
def n_min(alpha: float) -> int:
    """Smallest calibration size with a finite split-conformal quantile: ceil((1-alpha)/alpha)."""
    return int(np.ceil((1 - alpha) / alpha - 1e-9))


def conformal_quantile(scores: Iterable[float], alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest score; +inf if the sample is too small."""
    s = np.asarray(list(scores) if not isinstance(scores, np.ndarray) else scores, dtype=float)
    n = len(s)
    if n == 0:
        return np.inf
    level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.inf if level > 1 else float(np.quantile(s, level, method="higher"))


def lac_scores(proba: np.ndarray) -> np.ndarray:
    """LAC non-conformity score of every class: 1 - p(class | x)."""
    return 1.0 - np.asarray(proba, dtype=np.float32)


def aps_scores(proba: np.ndarray) -> np.ndarray:
    """Non-randomised APS score: total probability of classes at least as likely as the class."""
    P = np.asarray(proba, dtype=np.float32)
    order = np.argsort(-P, axis=1)
    cs = np.cumsum(np.take_along_axis(P, order, 1), axis=1)
    S = np.empty_like(P)
    np.put_along_axis(S, order, np.minimum(cs, 1.0), 1)
    return S


_SCORES = {"lac": lac_scores, "aps": aps_scores}


# ----------------------------------------------------------------------------- base class
class _FamilyCP:
    """Shared machinery: family-level prediction sets from per-family thresholds."""

    def __init__(self, alpha: float = 0.05, score: str = "lac"):
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie in (0, 1)")
        if score not in _SCORES:
            raise ValueError(f"score must be one of {sorted(_SCORES)}")
        self.alpha = alpha
        self.score = score
        self.thresholds_: Optional[np.ndarray] = None

    def _true_family_scores(self, proba_cal, family_cal):
        S = _SCORES[self.score](proba_cal)
        fam = np.asarray(family_cal, dtype=int)
        return S[np.arange(len(fam)), fam], fam, S.shape[1]

    def predict_set(self, proba: np.ndarray) -> np.ndarray:
        """Boolean matrix (n, n_families): family g is in C(x) iff score(x, g) <= tau_g."""
        if self.thresholds_ is None:
            raise RuntimeError("call fit() first")
        return _SCORES[self.score](proba) <= (self.thresholds_[None, :] + _EPS)

    def triage(self, proba: np.ndarray):
        """Return (decision, family): decision is 'automate' for singleton sets, else 'escalate'.

        ``family`` is the single family of a singleton set and -1 otherwise.
        """
        sets = self.predict_set(proba)
        size = sets.sum(1)
        decision = np.where(size == 1, "automate", "escalate")
        family = np.where(size == 1, sets.argmax(1), -1)
        return decision, family


# ----------------------------------------------------------------------------- SubMax-CP
class SubMaxCP(_FamilyCP):
    """Sub-type-max conformal prediction.

    Parameters
    ----------
    alpha : float
        Target miscoverage; every sufficiently calibrated sub-type is covered with prob. >= 1-alpha.
    pool : bool
        Pool sub-types with fewer than ``n_min(alpha)`` calibration samples within their family
        (recommended; without pooling, one rare sub-type forces its family into every set).
    score : {"lac", "aps"}
        Non-conformity score (LAC is recommended for triage).

    Attributes (after ``fit``)
    --------------------------
    thresholds_ : ndarray (n_families,)
        Family thresholds tau_g.
    subtype_thresholds_ : dict
        q_s for every sub-type with at least ``n_min`` calibration samples.
    threshold_source_ : dict
        For each family, the sub-type (or ``"<pool>"`` / ``"<family>"``) that sets tau_g.
        Useful to see which attack drives the analyst workload.
    """

    def __init__(self, alpha: float = 0.05, pool: bool = True, score: str = "lac"):
        super().__init__(alpha, score)
        self.pool = pool
        self.subtype_thresholds_: Dict[Hashable, float] = {}
        self.threshold_source_: Dict[int, Hashable] = {}

    def fit(self, proba_cal: np.ndarray, family_cal: Sequence[int], subtype_cal: Sequence[Hashable]):
        """Calibrate on family probabilities ``proba_cal`` (n, n_families), integer family labels
        ``family_cal`` (0 .. n_families-1) and sub-type labels ``subtype_cal`` (any hashable)."""
        a = self.alpha
        st, fam, G = self._true_family_scores(proba_cal, family_cal)
        sub = np.asarray(subtype_cal)
        subtypes = list(dict.fromkeys(sub.tolist()))
        sub_family = {}
        for s in subtypes:
            fams = np.unique(fam[sub == s])
            if len(fams) != 1:
                raise ValueError(f"sub-type {s!r} occurs with several families {fams.tolist()}")
            sub_family[s] = int(fams[0])
        q_family = np.array([conformal_quantile(st[fam == g], a) for g in range(G)])
        nm = n_min(a)
        tau = q_family.copy()
        self.subtype_thresholds_, self.threshold_source_ = {}, {g: "<family>" for g in range(G)}
        for g in range(G):
            members = [s for s in subtypes if sub_family[s] == g]
            if not members:
                continue
            scores = {s: st[sub == s] for s in members}
            if not self.pool:
                cand = {s: conformal_quantile(scores[s], a) for s in members}
            else:
                big = [s for s in members if len(scores[s]) >= nm]
                small = [s for s in members if s not in big]
                cand = {s: conformal_quantile(scores[s], a) for s in big}
                if small:
                    pooled = np.concatenate([scores[s] for s in small])
                    cand["<pool>"] = conformal_quantile(pooled, a) if len(pooled) >= nm else q_family[g]
            for s, q in cand.items():
                if s != "<pool>" and np.isfinite(q):
                    self.subtype_thresholds_[s] = q
            src = max(cand, key=lambda k: cand[k])
            tau[g] = cand[src]
            self.threshold_source_[g] = src
        self.thresholds_ = tau
        return self


# ----------------------------------------------------------------------------- baseline
class FamilyMondrianCP(_FamilyCP):
    """Standard class-conditional (Mondrian) CP at the family level: one threshold per family.

    Guarantees coverage per family only; sub-types inside a family can be badly under-covered.
    """

    def fit(self, proba_cal: np.ndarray, family_cal: Sequence[int], subtype_cal=None):
        st, fam, G = self._true_family_scores(proba_cal, family_cal)
        self.thresholds_ = np.array([conformal_quantile(st[fam == g], self.alpha) for g in range(G)])
        return self


# ----------------------------------------------------------------------------- evaluation
def coverage_report(sets: np.ndarray, family: Sequence[int], subtype: Sequence[Hashable]):
    """Per-sub-type coverage of the true family plus escalation statistics.

    Returns a dict with ``coverage`` (overall), ``per_subtype`` (dict), ``worst_subtype``,
    ``escalation`` (share of sets with size != 1), ``empty`` and ``ambiguous`` shares.
    """
    fam = np.asarray(family, dtype=int)
    sub = np.asarray(subtype)
    hit = sets[np.arange(len(fam)), fam]
    size = sets.sum(1)
    per = {s: float(hit[sub == s].mean()) for s in dict.fromkeys(sub.tolist())}
    return {
        "coverage": float(hit.mean()),
        "per_subtype": per,
        "worst_subtype": min(per, key=per.get),
        "worst_subtype_coverage": min(per.values()),
        "escalation": float((size != 1).mean()),
        "empty": float((size == 0).mean()),
        "ambiguous": float((size >= 2).mean()),
    }
