"""Small statistics helpers for the P1 experiments (no I/O, no plotting).

* ``cluster_boot``: question-clustered bootstrap CI of any statistic of a frame;
* ``spearman``: Spearman rank correlation (ties averaged);
* ``holm``: Holm-Bonferroni adjusted p-values;
* ``fold_spread``: per-fold differences (method minus reference) from a harness CV result, so that every
  scheme can be reported as mean +- sd across folds next to the pooled bootstrap CI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

SEED = 433


def spearman(x, y) -> float:
    """Spearman rank correlation of two 1-D arrays (average ranks for ties; nan if either is constant)."""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_reps(frame: pd.DataFrame, stat, n_boot: int = 1000, seed: int = SEED,
              group: str = "split_group_id") -> np.ndarray:
    """Bootstrap replicates of ``stat(frame)`` resampling whole questions (non-finite replicates dropped).

    Args:
        frame: rows to resample (one question = all rows with the same ``group`` value).
        stat: function frame -> float.
        n_boot: number of replicates; seed: RNG seed.
    Returns:
        1-D array of finite replicates.
    """
    rng = np.random.default_rng(seed)
    blocks = list(frame.groupby(group, sort=True).indices.values())
    reps = np.array([stat(frame.iloc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])])
                     for _ in range(n_boot)], float)
    return reps[np.isfinite(reps)]


def cluster_boot(frame: pd.DataFrame, stat, n_boot: int = 1000, seed: int = SEED,
                 group: str = "split_group_id") -> tuple[float, float, float]:
    """Point estimate and 95% percentile CI of ``stat(frame)`` (question-clustered bootstrap).

    Returns:
        (estimate, lower, upper).
    """
    reps = boot_reps(frame, stat, n_boot, seed, group)
    lo, hi = np.percentile(reps, [2.5, 97.5]) if len(reps) else (np.nan, np.nan)
    return float(stat(frame)), float(lo), float(hi)


def boot_p(estimate: float, reps) -> float:
    """Two-sided p-value for 'statistic = 0' from a normal approximation with the bootstrap standard error.

    (Percentile counts cannot resolve p-values below 1 / n_boot, which a Holm correction over many tests needs.)
    """
    reps = np.asarray(reps, float)
    se = reps.std(ddof=1) if len(reps) > 1 else np.nan
    if not np.isfinite(se) or se == 0:
        return float("nan")
    return float(2 * norm.sf(abs(estimate) / se))


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as the input; nan stays nan)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def row_brier(frame: pd.DataFrame, route) -> np.ndarray:
    """Per-row Brier score of a routing vector (needs y, p_direct, p_routed)."""
    r = np.asarray(route, float)
    y = frame["y"].to_numpy(float)
    return (1 - r) * (frame["p_direct"].to_numpy(float) - y) ** 2 + r * (frame["p_routed"].to_numpy(float) - y) ** 2


def fold_spread(res: dict, train: pd.DataFrame, fraction: float = 0.2) -> dict:
    """Mean and sd across the outer folds of (method minus gate) and (method minus always-direct).

    The harness pools the out-of-fold scores into one routing decision; here the pooled route is split back
    by fold (by held-out partition for LOPO and forward chaining) and the mean row-level difference is taken
    within each fold. Args: ``res`` from ``H.cross_validate*``; ``train`` the frame it was run on.
    Returns: dict with ``vs_gate_mean``, ``vs_gate_sd``, ``vs_direct_mean``, ``vs_direct_sd``, ``n_folds``.
    """
    from router_harness import route_top_fraction
    rows = res.get("rows", np.arange(len(train)))
    sub = train.iloc[rows]
    pos = {r: i for i, r in enumerate(rows)}
    gate = route_top_fraction(sub, sub["direct_uncertainty"], fraction)
    mine, g, d = row_brier(sub, res["route"]), row_brier(sub, gate), row_brier(sub, np.zeros(len(sub)))
    vg, vd = [], []
    for _, va in res["folds"]:
        k = np.array([pos[i] for i in va if i in pos])
        if len(k):
            vg.append((mine[k] - g[k]).mean())
            vd.append((mine[k] - d[k]).mean())
    return {"vs_gate_mean": float(np.mean(vg)), "vs_gate_sd": float(np.std(vg, ddof=1)),
            "vs_direct_mean": float(np.mean(vd)), "vs_direct_sd": float(np.std(vd, ddof=1)), "n_folds": len(vg)}
