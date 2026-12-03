"""Within-fold routing of R5 Step 1 (experiments/p1_step28_within_fold.py): same budget as the harness rule,
no cross-fold comparisons, and the gate's own scores give no difference."""
import numpy as np
import pandas as pd

import router_harness as H
from experiments.p1_step28_within_fold import fold_quotas, route_within_folds


def _toy(n_blocks=3, per_block=23, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_blocks):
        for i in range(per_block):
            rows.append({"row_id": len(rows), "model": f"m{b % 2}", "date_partition": f"p{b}",
                         "split_group_id": f"q{len(rows) // 2}", "s": rng.normal()})
    return pd.DataFrame(rows)


def _folds(frame, k=5):
    g = frame["split_group_id"].to_numpy()
    q = sorted(set(g))
    fold = {x: i % k for i, x in enumerate(q)}
    f = np.array([fold[x] for x in g])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def test_same_routed_count_per_block_as_harness():
    t = _toy()
    folds = _folds(t)
    r = route_within_folds(t, t["s"], folds, fold_quotas(t, folds))
    h = H.route_top_fraction(t, t["s"].to_numpy())
    assert r.sum() == h.sum()
    for _, idx in t.groupby(H.BLOCK).indices.items():
        assert r[idx].sum() == h[idx].sum()


def test_decision_invariant_to_per_fold_monotone_rescaling():
    t = _toy(seed=1)
    folds = _folds(t)
    q = fold_quotas(t, folds)
    s = t["s"].to_numpy().copy()
    rescaled = s.copy()
    for f, (_, va) in enumerate(folds):      # a different monotone transform per fold (as fold z-scoring does)
        rescaled[va] = (f + 1) * s[va] + 10 * f
    assert np.array_equal(route_within_folds(t, s, folds, q), route_within_folds(t, rescaled, folds, q))
    assert not np.array_equal(H.route_top_fraction(t, s), H.route_top_fraction(t, rescaled))
