"""Step 12 (judge review after Step 11): Table 1 baselines rerun on data-card columns only (train only).

The harness default FEATURE_COLUMNS of main include three paper-encoding-derived columns
(p_direct_paper_encoding, direct_uncertainty_paper_encoding, direct_encoding_disagreement). The reference ridge
uses them; the direct learners use direct_encoding_disagreement through extra_raw(). The pre-registered P1 method
uses none of them. This script reruns the three Table 1 baselines without them, so Table 1 is data-card only.

python experiments/p1_step12_datacard_baselines.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, evaluate_all, line, table, hide_api_notices  # noqa: E402
from methods._p1_direct import DirectDesign  # noqa: E402
from methods._p1_parts import extra_raw  # noqa: E402
from methods.p1_dt_gbm import DirectGBM  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.ridge_delta import RidgeDelta  # noqa: E402

STEP = "step12"
ENCODING_COLS = ["p_direct_paper_encoding", "direct_uncertainty_paper_encoding", "direct_encoding_disagreement"]
DATACARD_FEATURES = [c for c in H.FEATURE_COLUMNS if c not in ENCODING_COLS]


class DataCardDesign(DirectDesign):
    """DirectDesign without the encoding-disagreement column of extra_raw()."""

    def _raw(self, f, fit=False):
        """Core design of DirectDesign plus the extra columns except the encoding disagreement."""
        base = super()._raw(f, fit) if not self.extra else None
        if base is not None:
            return base
        self.extra = False
        try:
            core = super()._raw(f, fit)
        finally:
            self.extra = True
        return np.hstack([core, extra_raw(f).drop(columns=["enc_dis"]).to_numpy()])


class DataCardLogit(DirectLogitHelp):
    """Direct logistic baseline of 1[Delta > 0] on DataCardDesign (no encoding-disagreement column).

    Args:
        C, extra: as in ``DirectLogitHelp`` (inherited constructor).
    """

    name = "p1_dt_logit_datacard"

    def fit(self, frame):
        """Fit the logistic regression of 1[Delta > 0] on the data-card design.

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, m_).
        """
        from sklearn.linear_model import LogisticRegression
        self.d_ = DataCardDesign(extra=self.extra).fit(frame)
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit(self.d_.transform(frame), H.target_help(frame))
        return self


class DataCardGBM(DirectGBM):
    """Direct gradient-boosting baseline on DataCardDesign (no encoding-disagreement column).

    Args:
        target, max_depth, learning_rate, max_iter, l2, min_leaf, extra: as in ``DirectGBM`` (inherited).
    """

    name = "p1_dt_gbm_datacard"

    def fit(self, frame):
        """Fit the boosting model on the data-card design (regressor of Delta, or classifier of 1[Delta > 0]).

        Args:
            frame: training frame.

        Returns:
            self, fitted (attributes d_, m_).
        """
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        self.d_ = DataCardDesign(extra=self.extra).fit(frame)
        kw = dict(max_depth=self.max_depth, learning_rate=self.learning_rate, max_iter=self.max_iter,
                  l2_regularization=self.l2, min_samples_leaf=self.min_leaf, random_state=H.SEED)
        X = self.d_.raw(frame)
        if self.target == "delta":
            self.m_ = HistGradientBoostingRegressor(**kw).fit(X, H.target_delta(frame))
        else:
            self.m_ = HistGradientBoostingClassifier(**kw).fit(X, H.target_help(frame))
        return self


CANDIDATES = {
    "ridge_delta_a10_nomarket_datacard": lambda: RidgeDelta(alpha=10.0, feature_cols=DATACARD_FEATURES),
    "p1_dt_logit_C0.01_datacard": lambda: DataCardLogit(C=0.01),
    "p1_dt_gbm_help_datacard": lambda: DataCardGBM(target="help"),
}

if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    outs = [evaluate_all(k, f, step=STEP, notes="Table 1 baseline, data-card columns only, no market")
            for k, f in CANDIDATES.items()]
    for o in outs:
        print(line(o))
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)
