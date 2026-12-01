"""Conformity tests for P1 (supervisor decisions 2026-11-28). Run: pytest tests/

* the primary P1 method never sees a market column or is_augmented (through the harness),
* it does not read them even when they are handed to it directly (scrambling them changes nothing),
* the committed submission is the no-market, data-card P1 method fit on train only,
* the single validation look is logged and the script refuses a second one.
No test here evaluates anything on validation.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import router_harness as H  # noqa: E402
from experiments import p1_final  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.p1_ystar import P1YStar  # noqa: E402

train, validation, test = H.load_data(ROOT / "data")
BANNED = set(H.MARKET_FEATURES) | set(H.EXCLUDED_FEATURES)


class SpyFinal(P1TunedBlend):
    """The pre-registered primary method, recording every column set it is given."""
    seen: list = []

    def fit(self, frame):
        SpyFinal.seen.append(set(frame.columns))
        return super().fit(frame)

    def score(self, frame):
        SpyFinal.seen.append(set(frame.columns))
        return super().score(frame)


def test_primary_method_is_no_market():
    assert "use_market" not in p1_final.FINAL_KW
    m = p1_final.final_factory()
    assert m.use_market is False and m.base == "exact" and m.inner == "lopo"


def test_primary_method_never_sees_market_or_is_augmented():
    SpyFinal.seen = []
    folds = H.make_folds(train, n_splits=3)
    H.cross_validate(lambda: SpyFinal(**p1_final.FINAL_KW), train, folds=folds, n_boot=10)
    assert len(SpyFinal.seen) >= 6
    assert all(not (cols & BANNED) for cols in SpyFinal.seen)


def _scrambled(frame, seed=0):
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for c in BANNED:
        if c in out.columns:
            out[c] = rng.permutation(out[c].to_numpy())
    return out


def test_p1_methods_do_not_read_banned_columns_even_if_given():
    """Fit/score on the full frames, with the banned columns scrambled: scores must not change."""
    tr, te = train.copy(), H.strip_outcomes(test, use_market=True).assign(is_augmented=test["is_augmented"])
    for factory in (lambda: P1TunedBlend(**p1_final.FINAL_KW), P1ExactGain, P1YStar, DirectLogitHelp):
        a = factory().fit(tr).score(te)
        b = factory().fit(_scrambled(tr, 1)).score(_scrambled(te, 2))
        assert np.allclose(a, b), type(factory()).__name__


def test_submission_is_primary_fit_on_train():
    sub = pd.read_csv(ROOT / "results" / "submission_p1.csv")
    template = pd.read_csv(ROOT / "data" / "submission_template.csv")
    assert sub["row_id"].tolist() == template["row_id"].tolist()
    m = H._fit_method(p1_final.final_factory(), train, "test fit")              # harness view: no market
    score = H._score_method(m, test, "test score")
    assert np.allclose(sub["routing_score"], score)
    assert np.allclose(sub["predicted_brier_improvement"], m.base_.expected_gain(H.strip_outcomes(test)))
    assert (sub["route_at_primary_budget"] == H.route_top_fraction(test, score, H.PRIMARY_FRACTION)).all()


def test_single_validation_look_is_logged_and_not_repeatable():
    log = pd.read_csv(H.DEFAULT_LOG, dtype=str, keep_default_na=False)
    fin = log[(log["stage"] == "final") & (log["owner"] == p1_final.OWNER)]
    assert sorted(fin["name"]) == [p1_final.FINAL_NAME, p1_final.FINAL_NAME + "_mkt"]
    assert "SECONDARY" in fin.loc[fin["name"] == p1_final.FINAL_NAME + "_mkt", "notes"].item()
    assert p1_final.already_looked()
