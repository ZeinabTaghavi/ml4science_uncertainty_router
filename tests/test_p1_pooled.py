"""Tests for the partial-pooling router (methods/p1_pooled.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import load_train, visible  # noqa: E402
from methods.p1_pooled import P1Pooled  # noqa: E402


def test_tau_zero_removes_the_per_llm_block():
    """With tau = 0 the per-LLM deviation columns are all zero (fully pooled model)."""
    f = visible(load_train())
    m = P1Pooled(taus=(0.0,)).fit(f)
    X = m._design(f, 0.0)
    assert m.tau_ == 0.0 and np.all(X[:, 3 + len(m.models_):] == 0)


def test_fit_is_fold_local_and_score_needs_no_outcomes():
    """Statistics come from the training frame; scoring works without y / p_routed and handles an unseen LLM."""
    f = visible(load_train())
    parts = sorted(f["date_partition"].unique())
    tr, te = f[f["date_partition"] != parts[0]], f[f["date_partition"] == parts[0]].copy()
    m = P1Pooled().fit(tr)
    assert np.allclose(m.mu_, m._core(tr).mean(axis=0))
    te.loc[te.index[:3], "model"] = "unseen-llm"
    s = m.score(te.drop(columns=["y", "p_routed"]))
    assert s.shape == (len(te),) and np.all(np.isfinite(s))
