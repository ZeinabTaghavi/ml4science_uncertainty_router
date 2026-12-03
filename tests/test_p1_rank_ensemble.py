"""Tests for the equal-weight rank ensemble (methods/p1_rank_ensemble.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import load_train, visible  # noqa: E402
from methods.p1_nested_select import count_convergence_warnings  # noqa: E402
from methods.p1_rank_ensemble import P1RankEnsemble  # noqa: E402


def test_scores_are_row_wise_percentiles_of_training_scores():
    """Scoring a subset gives the same numbers as scoring the full frame; values lie in [0, 1]."""
    f = visible(load_train())
    parts = sorted(f["date_partition"].unique())
    tr, te = f[f["date_partition"] != parts[-1]], f[f["date_partition"] == parts[-1]]
    m = P1RankEnsemble(("gate", "fe_logit_F0")).fit(tr)
    full = m.score(te.drop(columns=["y", "p_routed"]))
    assert np.allclose(full[:10], m.score(te.iloc[:10])) and full.min() >= 0 and full.max() <= 1


def test_count_convergence_warnings_counts_and_returns():
    """The helper returns the function's result and counts ConvergenceWarnings only."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    def f():
        warnings.warn("x", ConvergenceWarning)
        warnings.warn("y", FutureWarning)
        return 7

    assert count_convergence_warnings(f) == (7, 1)
