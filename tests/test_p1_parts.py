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
