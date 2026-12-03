"""Tests for the recency-weighted routers (methods/p1_recency.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import load_train, visible  # noqa: E402
from methods.p1_recency import P1Recency, partition_age, recency_weights  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402


def _train():
    return visible(load_train())


def test_weights_decay_with_age_and_infinite_half_life_is_uniform():
    """Latest partition has age 0 and the largest weight; h = inf gives equal weights."""
    f = _train()
    age = partition_age(f)
    assert age.min() == 0 and age.max() == f["date_partition"].nunique() - 1
    w = recency_weights(f, 2.0)
    assert np.isclose(w.mean(), 1.0) and w[age == 0].min() > w[age == age.max()].max()
    assert np.all(recency_weights(f, np.inf) == 1.0)


def test_shifted_gate_with_unit_weights_matches_unweighted():
    """Equal row weights leave the shifted gate's choice unchanged."""
    f = _train()
    a = P1ShiftedGate(bags=5).fit(f)
    b = P1ShiftedGate(bags=5).fit(f, row_weight=np.ones(len(f)))
    assert a.pairs_ == b.pairs_


def test_recency_uses_training_rows_only_and_is_deterministic():
    """The half-life is chosen from the training frame; scores need no outcome columns and repeat exactly."""
    f = _train()
    parts = sorted(f["date_partition"].unique())
    tr, te = f[f["date_partition"] < parts[-1]], f[f["date_partition"] == parts[-1]]
    m1, m2 = P1Recency("logit_F0").fit(tr), P1Recency("logit_F0").fit(tr)
    assert m1.half_life_ == m2.half_life_ and set(m1.inner_brier_) == set(m1.half_lives)
    s = m1.score(te.drop(columns=["y", "p_routed"]))
    assert np.allclose(s, m2.score(te)) and np.all(np.isfinite(s))


def test_short_frame_falls_back_to_unweighted():
    """With fewer than 3 partitions there is no inner forward fold and h = inf."""
    f = _train()
    parts = sorted(f["date_partition"].unique())
    m = P1Recency("logit_F0").fit(f[f["date_partition"].isin(parts[:2])])
    assert m.inner_brier_ == {} and m.half_life_ == np.inf
