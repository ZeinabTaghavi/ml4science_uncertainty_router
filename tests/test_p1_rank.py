"""Tests for the pairwise ranking router (methods/p1_rank.py): pair construction and leakage safety."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import visible  # noqa: E402
from methods.p1_rank import P1PairwiseRank, block_pairs, pair_data  # noqa: E402


def _train():
    train, _, _ = H.load_data(Path(__file__).resolve().parents[1] / "data")
    return train


def test_block_pairs_stay_within_blocks():
    f = pd.DataFrame({"model": ["a", "a", "b", "a", "b"], "date_partition": ["1", "1", "1", "2", "1"]})
    i, j = block_pairs(f)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (2, 4)]
    i, j = block_pairs(f, rows=[0, 2, 3])
    assert len(i) == 0


def test_pair_data_symmetric_and_drops_ties():
    X = np.array([[1.0], [2.0], [3.0]])
    d = np.array([0.1, 0.1, -0.2])
    Z, y, w = pair_data(X, d, np.array([0, 0, 1]), np.array([1, 2, 2]))
    assert len(Z) == 4 and set(y) == {0, 1}
    np.testing.assert_allclose(Z[:2], -Z[2:])
    np.testing.assert_allclose(w, 0.3)


def test_score_uses_only_visible_columns_and_is_rowwise():
    """Fit on the harness fit view, score the outcome-free view; a row's score does not depend on other rows."""
    train = _train()
    fit_frame = train[train["date_partition"] != sorted(train["date_partition"].unique())[-1]]
    m = P1PairwiseRank("F0", C_grid=(0.1, 1.0)).fit(visible(fit_frame))
    test = H.strip_outcomes(train)
    s = m.score(test)
    assert not set(H.MARKET_FEATURES) & set(test.columns) and "y" not in test.columns
    np.testing.assert_allclose(m.score(test.iloc[:50]), s[:50])
    assert m.C_ in (0.1, 1.0) and m.n_iter_ < 5000
