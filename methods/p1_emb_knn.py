"""SECONDARY (text), R7: a kNN "routing history" feature from frozen question embeddings, added to the F0 logistic model.

For a row with question q and LLM m, with cosine similarity of the question embeddings (methods/_p1_emb.py):
* knn_pooled: mean Delta (over all LLMs' rows) of the K training questions most similar to q;
* knn_same:   Delta of LLM m on the K most similar training questions that have a row of LLM m.
The model is an L2 logistic regression of 1[Delta > 0] on [F0, knn_pooled, knn_same] (kNN features z-scored with
training statistics); (K, C) is chosen inside fit() by inner question-grouped CV (log loss).

Leakage safety (tests/test_p1_emb_knn.py):
* the neighbour index holds TRAINING questions only (the frame passed to fit()); score() never reads an outcome;
* inside fit() the feature of a training row is computed out-of-fold, leaving the row's own question out
  (leave-one-question-out: a question is never its own neighbour), and in the inner CV the held-out part's features
  come from the inner training part only;
* at scoring time a training question with the same split_group_id as the scored row is also excluded (cannot
  happen under question-grouped folds; a guard for in-sample diagnostics).
The no-text twin is the same class with ``use_knn=False``: F0 alone, same C grid, same inner selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from methods._p1_emb import PRIMARY_POOLING, embed, l2_normalise
from methods._p1_fe_parts import inner_folds
from methods._p1_features import P1Features
from methods.p1_emb_logit import C_GRID
from router_harness import RouterMethod, target_help

K_GRID = (5, 10, 20)


class KnnIndex:
    """Training questions (unit embeddings), their mean Delta, and Delta per (question, LLM)."""

    def __init__(self, encoder="minilm", pooling=None):
        self.encoder, self.pooling = encoder, pooling or PRIMARY_POOLING[encoder]

    def fit(self, frame: pd.DataFrame) -> "KnnIndex":
        """Store the training questions of ``frame`` (one entry per split_group_id) and their outcomes."""
        g = frame["split_group_id"].to_numpy()
        self.groups_ = np.array(sorted(set(g)))
        pos = {q: i for i, q in enumerate(self.groups_)}
        first = frame.groupby("split_group_id", sort=True).head(1).set_index("split_group_id").loc[self.groups_]
        self.E_ = l2_normalise(embed(first.reset_index(), self.encoder, "question", self.pooling)[0])
        d = frame["brier_improvement"].to_numpy(float)
        self.mean_ = frame.assign(_d=d).groupby("split_group_id", sort=True)["_d"].mean().loc[self.groups_].to_numpy()
        self.models_ = sorted(frame["model"].astype(str).unique())
        self.by_model_ = {m: np.full(len(self.groups_), np.nan) for m in self.models_}
        for q, m, v in zip(g, frame["model"].astype(str), d):
            self.by_model_[m][pos[q]] = v
        return self

    def features(self, frame: pd.DataFrame, K: int) -> np.ndarray:
        """(n, 2) array [knn_pooled, knn_same] for ``frame``; a row's own split_group_id is never a neighbour.

        An LLM unseen in training gets the pooled value as its same-LLM value.
        """
        Q = l2_normalise(embed(frame, self.encoder, "question", self.pooling)[0])
        S = Q @ self.E_.T                                       # cosine similarity, (n, n_train_questions)
        own = frame["split_group_id"].to_numpy()[:, None] == self.groups_[None, :]
        S = np.where(own, -np.inf, S)
        order = np.argsort(-S, axis=1, kind="stable")
        out = np.zeros((len(frame), 2))
        for i, m in enumerate(frame["model"].astype(str).to_numpy()):
            ok = order[i][np.isfinite(S[i, order[i]])]
            out[i, 0] = self.mean_[ok[:K]].mean()
            if m in self.by_model_:
                v = self.by_model_[m][ok]
                v = v[np.isfinite(v)][:K]
                out[i, 1] = v.mean() if len(v) else out[i, 0]
            else:
                out[i, 1] = out[i, 0]
        return out


def knn_train_features(frame: pd.DataFrame, K: int, encoder="minilm", pooling=None) -> np.ndarray:
    """kNN features of the TRAINING rows themselves, leave-one-question-out (own question excluded)."""
    return KnnIndex(encoder, pooling).fit(frame).features(frame, K)


class P1EmbKNN(RouterMethod):
    """F0 + kNN routing-history features -> L2 logistic regression of 1[Delta > 0]; (K, C) by inner grouped CV.

    Args:
        encoder, pooling: question embedding (methods/_p1_emb.py); pooling None = encoder's primary pooling.
        use_knn: False = the no-text twin (F0 only).
        K_grid, C_grid: inner-CV grids.
    """

    name = "p1_emb_knn"

    def __init__(self, encoder="minilm", pooling=None, use_knn=True, K_grid=K_GRID, C_grid=C_GRID):
        self.encoder, self.pooling, self.use_knn = encoder, pooling, use_knn
        self.K_grid, self.C_grid = tuple(K_grid), tuple(C_grid)

    def _design(self, fe, idx, frame, K, stats=None, train_rows=False):
        """[F0, z-scored kNN features]; kNN stats (mu, sd) fitted when ``stats`` is None."""
        X = fe.transform(frame).to_numpy()
        if not self.use_knn:
            return X, None
        F = idx.features(frame, K)          # own question excluded: leave-one-question-out for training rows
        if stats is None:
            stats = (F.mean(0), F.std(0) + 1e-12)
        return np.hstack([X, (F - stats[0]) / stats[1]]), stats

    def fit(self, frame):
        """Choose (K, C) by inner grouped CV; refit index, scaling and model on the whole training frame.

        Args:
            frame: training frame.
        Returns:
            self (attributes chosen_, inner_loss_, fe_, idx_, stats_, m_, n_features_).
        """
        y, loss = target_help(frame), {}
        Ks = self.K_grid if self.use_knn else (0,)
        for K in Ks:
            per = {C: [] for C in self.C_grid}
            for a, b in inner_folds(frame):
                fa, fb = frame.iloc[a], frame.iloc[b]
                fe = P1Features("F0").fit(fa)
                idx = KnnIndex(self.encoder, self.pooling).fit(fa) if self.use_knn else None
                Xa, st = self._design(fe, idx, fa, K)
                Xb, _ = self._design(fe, idx, fb, K, st)
                for C in self.C_grid:
                    p = LogisticRegression(C=C, max_iter=5000).fit(Xa, y[a]).predict_proba(Xb)[:, 1]
                    per[C].append(log_loss(y[b], p, labels=[0, 1]))
            loss.update({(K, C): float(np.mean(v)) for C, v in per.items()})
        self.inner_loss_ = loss
        K, C = min(loss, key=loss.get)
        self.chosen_ = {"K": K, "C": C}
        self.fe_ = P1Features("F0").fit(frame)
        self.idx_ = KnnIndex(self.encoder, self.pooling).fit(frame) if self.use_knn else None
        X, self.stats_ = self._design(self.fe_, self.idx_, frame, K)
        self.m_ = LogisticRegression(C=C, max_iter=5000).fit(X, y)
        self.n_features_ = X.shape[1]
        return self

    def score(self, frame):
        """Predicted P(Delta > 0) (higher = route first); kNN features from the training index only."""
        X, _ = self._design(self.fe_, self.idx_, frame, self.chosen_["K"], self.stats_)
        return self.m_.predict_proba(X)[:, 1]
