"""Nested model selection as a router (round 2): the choice among candidate routers is made INSIDE fit().

Round 0 chose the configuration of the pre-registered method (base model, inner scheme, y* kind) by comparing
outer LOPO / forward results on the same folds that are then reported, which makes those numbers optimistic.
``P1NestedSelect`` removes this: given a dict of candidate factories, fit() runs an inner
leave-one-date-partition-out loop on the TRAINING frame only, routes each held-out partition with the harness
rule (top ``fraction`` per model x date block), picks the candidate with the lowest inner Brier, and refits it
on the whole frame. Evaluated by the harness, its outer scores are a selection-adjusted estimate of the
"best of these candidates" procedure. date_partition only defines the inner folds; it is never a feature.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from router_harness import PRIMARY_FRACTION, RouterMethod, route_top_fraction


def count_convergence_warnings(fn):
    """Call ``fn()`` and return (result, number of sklearn ConvergenceWarnings it raised).

    ConvergenceWarnings are counted (not hidden silently). Library API notices (FutureWarning,
    DeprecationWarning, e.g. scikit-learn's announcements of changed defaults) are dropped because they say nothing
    about the fit; every other warning is re-raised.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    n = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    for w in caught:
        if not issubclass(w.category, (ConvergenceWarning, FutureWarning, DeprecationWarning)):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return out, n


def routed_brier(frame, route) -> np.ndarray:
    """Per-row Brier score of a routing decision (routed rows use p_routed); training frames only."""
    y = frame["y"].to_numpy(float)
    p = np.where(route == 1, frame["p_routed"].to_numpy(float), frame["p_direct"].to_numpy(float))
    return (p - y) ** 2


def inner_lopo_brier(factory, frame, fraction=PRIMARY_FRACTION) -> float:
    """Mean Brier of a candidate under leave-one-date-partition-out inside ``frame``.

    Args:
        factory: zero-argument callable returning an unfitted router.
        frame: training frame (with outcomes; never validation or test).
        fraction: routed share per model x date block.
    Returns:
        Mean row Brier over all held-out partitions, or ``inf`` if the candidate cannot be fitted on one of the
        inner training folds (e.g. a forward-chaining blend on a fold with too few date partitions); such a
        candidate is then not available in this outer fold.
    """
    parts = frame["date_partition"].to_numpy()
    losses = []
    for p in sorted(set(parts)):
        tr, va = frame[parts != p], frame[parts == p]
        try:
            m, _ = count_convergence_warnings(lambda: factory().fit(tr))
        except ValueError:
            return float("inf")
        losses.append(routed_brier(va, route_top_fraction(va, m.score(va), fraction)))
    return float(np.concatenate(losses).mean())


class _Named:
    """A candidate factory whose repr is its name, so that the harness config hash is stable across runs."""

    def __init__(self, name, factory):
        self.name, self.factory = name, factory

    def __call__(self):
        return self.factory()

    def __repr__(self):
        return self.name


class P1NestedSelect(RouterMethod):
    """Router that selects one of several candidate routers by inner LOPO inside fit().

    Args:
        candidates: dict name -> zero-argument factory of an unfitted router.
        fraction: routed share per block used by the inner criterion.
    """

    name = "p1_nested_select"

    def __init__(self, candidates: dict, fraction=PRIMARY_FRACTION):
        self.candidates = {k: _Named(k, f) for k, f in candidates.items()}
        self.fraction = fraction

    def fit(self, frame):
        """Score every candidate by inner LOPO on ``frame``, keep the best (ties: first in dict order), refit it.

        Returns:
            self, with ``inner_brier_`` (name -> inner Brier), ``chosen_``, the refitted ``model_`` and
            ``n_convergence_warnings_`` of the refit.
        """
        self.inner_brier_ = {k: inner_lopo_brier(f, frame, self.fraction) for k, f in self.candidates.items()}
        best = min(self.inner_brier_.values())
        self.chosen_ = next(k for k, v in self.inner_brier_.items() if v <= best + 1e-12)
        self.model_, self.n_convergence_warnings_ = count_convergence_warnings(
            lambda: self.candidates[self.chosen_]().fit(frame))
        return self

    def score(self, frame):
        """Scores of the selected candidate."""
        return self.model_.score(frame)
