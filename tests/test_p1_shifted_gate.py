"""Tests for the shifted asymmetric gate and the nested selector (methods/p1_shifted_gate.py, p1_nested_select.py)."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import visible  # noqa: E402
from methods.p1_nested_select import P1NestedSelect  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate, tent  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402


def _train():
    train, _, _ = H.load_data(Path(__file__).resolve().parents[1] / "data")
    return train


def test_tent_at_gate_values_orders_like_the_gate():
    p = np.linspace(0, 1, 101)
    assert spearmanr(tent(p, 0.5, 1.0), 1 - np.abs(2 * p - 1)).correlation > 0.999
    assert tent(0.4, 0.4, 0.5) == 0 and tent(1.0, 0.4, 0.5) > tent(0.0, 0.4, 0.5)


def test_shifted_gate_fit_is_fold_local_and_deterministic():
    train = _train()
    fold = train[train["date_partition"] != sorted(train["date_partition"].unique())[0]]
    a = P1ShiftedGate(bags=5).fit(visible(fold))
    b = P1ShiftedGate(bags=5).fit(visible(fold))
    assert a.pairs_ == b.pairs_ and len(a.pairs_) == 5
    test = H.strip_outcomes(train)
    np.testing.assert_allclose(a.score(test.iloc[:40]), a.score(test)[:40])


def test_nested_select_picks_lowest_inner_brier():
    train = _train()
    m = P1NestedSelect({"gate": UncertaintyGate, "shifted": P1ShiftedGate}).fit(visible(train))
    assert m.chosen_ == min(m.inner_brier_, key=m.inner_brier_.get)
    assert repr(m.candidates["gate"]) == "gate"
