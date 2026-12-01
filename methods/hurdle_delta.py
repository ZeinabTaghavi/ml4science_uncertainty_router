"""Hurdle expected-Delta router (tutorial method P2a).

Plain-language idea
-------------------
Routing helps on some rows (Delta > 0) and hurts on others (Delta <= 0). Instead of predicting Delta with one
formula, we split the question in three small ones and multiply them:

    expected Delta = P(help) * typical gain  +  P(harm) * typical loss

* P(help)        : a logistic regression ("how likely is it that routing helps this row?")
* typical gain   : a ridge regression fitted only on the rows where routing helped (Delta > 0)
* typical loss   : a ridge regression fitted only on the rows where routing hurt (Delta <= 0; a negative number)

score = the expected Delta (higher = route first). Knobs: ``C`` (smaller = more regularised logistic),
``alpha`` (ridge penalty), ``with_model``, ``with_cost``, ``use_market`` (default False = PRIMARY, no-market
analysis; True = SECONDARY comparison, run it with ``H.cross_validate(..., use_market=True)``).
"""
from sklearn.linear_model import LogisticRegression, Ridge

from methods._common import engineered
from router_harness import RouterMethod, target_delta


class HurdleDelta(RouterMethod):
    name = "hurdle_delta"

    def __init__(self, C=0.3, alpha=10.0, with_model=True, with_cost=False, use_market=False):
        self.C, self.alpha, self.with_model, self.with_cost = C, alpha, with_model, with_cost
        self.use_market = use_market

    def _Z(self, frame, fit=False):
        X = engineered(frame, self.with_model, self.with_cost, self.use_market)
        if fit:                                    # statistics are learned on the training rows only
            self.cols_ = list(X.columns)
            self.mu_, self.sd_ = X.mean(), X.std(ddof=0).replace(0, 1)
        return ((X[self.cols_] - self.mu_) / self.sd_).clip(-5, 5).to_numpy()

    def fit(self, frame):
        Z = self._Z(frame, fit=True)
        delta = target_delta(frame)
        helped = delta > 0
        self.clf_ = LogisticRegression(C=self.C, max_iter=2000).fit(Z, helped.astype(int))
        self.gain_ = Ridge(alpha=self.alpha).fit(Z[helped], delta[helped])
        self.loss_ = Ridge(alpha=self.alpha).fit(Z[~helped], delta[~helped])
        self.n_features_ = len(self.cols_)
        return self

    def score(self, frame):
        Z = self._Z(frame)
        p_help = self.clf_.predict_proba(Z)[:, 1]
        return p_help * self.gain_.predict(Z) + (1 - p_help) * self.loss_.predict(Z)
