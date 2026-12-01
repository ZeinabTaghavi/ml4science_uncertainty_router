"""Tests for the P1 building blocks (methods/_p1_parts.py). Run: pytest tests/"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import router_harness as H  # noqa: E402
from methods._p1_parts import P1Modular, RoutedMean, RoutedVar, YStar, extra_raw  # noqa: E402

train, validation, test = H.load_data(ROOT / "data")


def test_components_are_rowwise_and_use_no_hidden_columns():
    vis_train = H.visible_view(train)
    vis_test = H.visible_view(test)
    for kind in ("platt", "platt_pm", "spline", "spline_pm", "isotonic"):
        ys = YStar(kind=kind, extra=kind == "spline").fit(vis_train)
        full = ys.predict(vis_test)
        assert np.all((full > 0) & (full < 1))
        assert np.allclose(full[:7], ys.predict(vis_test.iloc[:7]))
    for kind in ("linear", "linear_pm", "spline", "logit"):
        rm = RoutedMean(kind=kind).fit(vis_train)
        pr = rm.predict(vis_test)
        assert np.all((pr >= 0) & (pr <= 1)) and np.allclose(pr[:5], rm.predict(vis_test.iloc[:5]))
    assert extra_raw(vis_test).notna().all().all()


def test_per_model_sigma2_is_constant_within_model():
    resid = np.random.default_rng(433).normal(size=len(train))
    s2 = RoutedVar("per_model").fit(train, resid).predict(train)
    assert (train.assign(s2=s2).groupby("model")["s2"].nunique() == 1).all()


def test_p1_modular_matches_formula_and_runs_in_harness():
    m = P1Modular().fit(H.visible_view(train))
    c = m.components(H.visible_view(validation))
    p = validation["p_direct"].to_numpy()
    assert np.allclose(c["gain"], (p - c["ystar"]) ** 2 - (c["p_routed_hat"] - c["ystar"]) ** 2 - c["sigma2"])
    r = H.cross_validate(P1Modular, train, n_boot=10)
    assert np.isfinite(r["oof_scores"]).all()


def test_p1_exact_identity_and_resolution_term():
    from methods.p1_exact import P1ExactGain
    m = P1ExactGain(routed_kind="shift", var="none").fit(H.visible_view(train))
    c = m.components(H.visible_view(validation))
    p, ys, m1, m0 = validation["p_direct"].to_numpy(), c["ystar"], c["m1"], c["m0"]
    # with m1 = m0 + kappa and no residual variance: gain = (p-y*)^2 - (m-y*)^2 + (2k - k^2) y*(1-y*), m = m0 + k y*
    k = m1 - m0
    mbar = m0 + k * ys
    inner = (m0 > 0) & (m1 < 1)
    alt = (p - ys) ** 2 - (mbar - ys) ** 2 + (2 * k - k ** 2) * ys * (1 - ys)
    assert np.allclose(c["gain"][inner], alt[inner])
    r0 = P1ExactGain(rest_weight=0.0).fit(H.visible_view(train))
    assert np.allclose(r0.score(H.visible_view(validation)), r0.components(H.visible_view(validation))["resolution"])


def test_tuned_blend_w1_is_gate_ranking_and_inner_uses_train_only():
    from methods.p1_tuned_blend import P1TunedBlend
    vis = H.visible_view(train)
    m = P1TunedBlend(fixed_w=1.0).fit(vis)
    s = m.score(H.visible_view(validation))
    u = validation["direct_uncertainty"].to_numpy()
    assert np.allclose(np.argsort(np.argsort(s)), np.argsort(np.argsort(u))) or np.corrcoef(s, u)[0, 1] > 0.9999
    early = train[train["date_partition"] < sorted(train["date_partition"].unique())[4]]
    t = P1TunedBlend().fit(H.visible_view(early))
    assert t.w_ in t.grid and len(t.inner_curve_) == len(t.grid)
