"""Tests for the round-2 P1 feature builder and statistics helpers (leakage safety first)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from experiments.p1_common import visible  # noqa: E402
from experiments.p1_stats import boot_p, fold_spread, holm, spearman  # noqa: E402
from methods._p1_features import FEATURE_SETS, FEATURE_SPEC, P1Features  # noqa: E402


@pytest.fixture(scope="module")
def data():
    tr, va, te = H.load_data(ROOT / "data")
    return tr, va, te


def _split(tr):
    folds = H.make_folds(tr)
    a, b = folds[0]
    return tr.iloc[a], tr.iloc[b]


@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_transform_uses_only_fit_fold_statistics(data, fs):
    """Fit on fold A; the features of fold B do not depend on any other row of B (no statistics from B)."""
    A, B = _split(data[0])
    fe = P1Features(fs).fit(H.strip_outcomes(A))
    full = fe.transform(H.strip_outcomes(B))
    one = pd.concat([fe.transform(H.strip_outcomes(B.iloc[[i]])) for i in range(5)], ignore_index=True)
    np.testing.assert_allclose(full.iloc[:5].to_numpy(), one.to_numpy())


def test_fit_statistics_change_with_fit_fold_only(data):
    """Scrambling the rows of B changes nothing in a builder fitted on A; refitting on B changes the statistics."""
    A, B = _split(data[0])
    fe = P1Features("F3").fit(A)
    before = fe.transform(B)
    rng = np.random.default_rng(0)
    B2 = B.copy()
    B2["direct_agent_cost"] = rng.permutation(B2["direct_agent_cost"].to_numpy())
    after = fe.transform(B2)
    unchanged = [c for c in before.columns if c != "cost_within_model"]
    np.testing.assert_allclose(before[unchanged].to_numpy(), after[unchanged].to_numpy())
    assert not np.allclose(fe.mu_.to_numpy(), P1Features("F3").fit(B).mu_.to_numpy())


def test_no_outcome_market_or_excluded_column_is_read(data):
    """Works on the outcome-free, market-free view; scrambling outcomes, market and is_augmented changes nothing."""
    tr = data[0]
    X = P1Features("F4").fit_transform(H.strip_outcomes(tr))
    assert X.notna().all().all() and len(X) == len(tr)
    rng = np.random.default_rng(1)
    banned = ["y", "p_routed", "delta", "brier_direct", "brier_routed", "is_augmented"] + H.MARKET_FEATURES
    scrambled = tr.copy()
    for c in banned:
        scrambled[c] = rng.permutation(scrambled[c].to_numpy())
    np.testing.assert_allclose(P1Features("F4").fit_transform(tr).to_numpy(),
                               P1Features("F4").fit_transform(scrambled).to_numpy())


def test_unseen_category_is_all_zero(data):
    tr = data[0]
    fe = P1Features("F3").fit(tr[tr["source"] != "infer"])
    X = fe.transform(tr[tr["source"] == "infer"])
    assert "source=infer" not in X.columns
    assert (X[[c for c in X.columns if c.startswith("source=")]].to_numpy() == 0).all()


def test_spec_covers_every_test_column(data):
    assert set(data[2].columns) <= set(FEATURE_SPEC)


def test_holm_and_spearman():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert boot_p(0.0, np.random.default_rng(0).normal(0, 1, 500)) > 0.9


def test_fold_spread_matches_pooled_mean(data):
    """For the grouped CV, the size-weighted mean of the per-fold differences equals the pooled difference."""
    tr = data[0]
    from methods.uncertainty_gate import UncertaintyGate
    res = H.cross_validate(lambda: UncertaintyGate(), tr, n_boot=50)
    fs = fold_spread(res, tr)
    assert fs["n_folds"] == 5 and abs(fs["vs_gate_mean"]) < 1e-12 and fs["vs_gate_sd"] < 1e-12


@pytest.mark.parametrize("make", [lambda: __import__("methods.p1_fe_direct", fromlist=["x"]).FEDirect("logit", "F3"),
                                  lambda: __import__("methods.p1_fe_direct", fromlist=["x"]).FEDirect("ridge", "F2"),
                                  lambda: __import__("methods.p1_fe_exact", fromlist=["x"]).P1ExactFE("F1", "F2")])
def test_fe_methods_score_ignores_banned_columns_and_other_rows(data, make):
    """score() depends only on the row itself and never on outcomes, market columns or is_augmented."""
    tr, va, _ = data
    A, B = _split(tr)
    m = make().fit(visible(A))
    view = B.copy()
    rng = np.random.default_rng(2)
    for c in ["y", "p_routed", "delta", "is_augmented"] + H.MARKET_FEATURES:
        view[c] = rng.permutation(view[c].to_numpy())
    s1 = m.score(H.strip_outcomes(B))
    s2 = m.score(view)
    np.testing.assert_allclose(s1, s2)
    np.testing.assert_allclose(s1[:3], m.score(H.strip_outcomes(B.iloc[:3])))


def test_inner_cv_choice_is_inside_fit(data):
    """The regularisation strength is chosen from the grid by inner grouped CV on the fitting frame."""
    from methods._p1_fe_parts import C_GRID
    from methods.p1_fe_direct import FEDirect
    m = FEDirect("logit", "F1").fit(data[0])
    assert m.chosen_["C"] in C_GRID and m.chosen_["n_iter"] < 5000
