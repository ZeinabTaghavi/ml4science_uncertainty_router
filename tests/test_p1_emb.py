"""R7 (secondary, text): leakage tests of the embedding routers, with synthetic embeddings (no cache needed).

kNN feature: a row's own question is never among its neighbours, the feature of a training row does not depend on
its own question's outcomes, and no statistic comes from the scored rows. PCA block: fitted on training rows only.
"""
import numpy as np
import pandas as pd
import pytest

import methods._p1_emb as E
import methods.p1_emb_knn as KNN
from methods.p1_emb_knn import KnnIndex, P1EmbKNN
from methods.p1_emb_logit import P1EmbLogit

MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]
DIM = 12


def _fake_embed(frame, encoder="minilm", field="question", pooling="mean"):
    """Deterministic pseudo-embedding of each text (a fixed function of the text, like the real cache)."""
    texts = E.field_text(frame, field)
    X = np.stack([np.random.default_rng(int(E.text_key(t)[:8], 16)).normal(size=DIM) for t in texts])
    missing = np.array([t.strip() == "" for t in texts], dtype=float)
    X[missing == 1] = 0
    return X, missing


@pytest.fixture(autouse=True)
def fake_cache(monkeypatch):
    monkeypatch.setattr(E, "embed", _fake_embed)
    monkeypatch.setattr(KNN, "embed", _fake_embed)


def _toy(n_q=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for q in range(n_q):
        for m in MODELS:
            p = float(rng.uniform(0.02, 0.98))
            y = int(rng.random() < p)
            pr = float(np.clip(p + rng.normal(0, 0.2), 0, 1))
            rows.append({"row_id": len(rows), "split_group_id": f"g{q}", "question_id": f"q{q}",
                         "question": f"Will event {q} happen?", "direct_response_text": f"analysis {q} {m}",
                         "model": m, "date_partition": f"p{q % 4}", "p_direct": p, "direct_uncertainty": 1 - abs(2 * p - 1),
                         "y": y, "p_routed": pr, "brier_improvement": (p - y) ** 2 - (pr - y) ** 2,
                         "direct_agent_cost": float(rng.uniform(0.01, 0.1)), "direct_response_word_count": 50,
                         "source": "polymarket", "question_word_count": 6})
    return pd.DataFrame(rows)


def test_own_question_is_never_a_neighbour():
    t = _toy()
    idx = KnnIndex().fit(t)
    Q = E.l2_normalise(_fake_embed(t)[0])
    S = Q @ idx.E_.T
    own = t["split_group_id"].to_numpy()[:, None] == idx.groups_[None, :]
    assert np.allclose(S[own], 1.0)           # without the exclusion the own question would be the nearest
    for K in (1, 5):
        F = idx.features(t, K)
        for i in range(0, len(t), 7):
            s = np.where(own[i], -np.inf, S[i])
            nn = np.argsort(-s, kind="stable")[:K]
            assert t["split_group_id"].iloc[i] not in set(idx.groups_[nn])
            assert np.isclose(F[i, 0], idx.mean_[nn].mean())


def test_training_feature_ignores_own_question_outcomes():
    t = _toy()
    F = KNN.knn_train_features(t, 5)
    t2 = t.copy()
    own = t2["split_group_id"] == "g3"
    t2.loc[own, "brier_improvement"] = 99.0      # change only question g3's outcomes
    F2 = KNN.knn_train_features(t2, 5)
    assert np.allclose(F[own.to_numpy()], F2[own.to_numpy()])
    assert not np.allclose(F, F2)                # other rows do use g3 as a neighbour


def test_scored_rows_use_training_statistics_only():
    t = _toy(seed=1)
    tr, te = t[t["split_group_id"].str[1:].astype(int) < 30], t[t["split_group_id"].str[1:].astype(int) >= 30]
    m = P1EmbKNN(K_grid=(5,), C_grid=(0.1,)).fit(tr)
    strip = ["y", "p_routed", "brier_improvement"]
    s1 = m.score(te.drop(columns=strip))
    te2 = te.copy()
    te2["brier_improvement"] = -te2["brier_improvement"]
    assert np.allclose(s1, m.score(te2.drop(columns=strip)))
    # stateless: scoring a subset gives the same numbers, so no statistic comes from the scored rows
    assert np.allclose(s1[:7], m.score(te.drop(columns=strip).iloc[:7]))
    # the neighbour index holds training questions only
    assert set(m.idx_.groups_) == set(tr["split_group_id"])


def test_inner_cv_features_of_held_out_part_come_from_its_training_part():
    t = _toy(seed=2)
    a, b = t[t["split_group_id"].isin([f"g{i}" for i in range(30)])], t[~t["split_group_id"].isin([f"g{i}" for i in range(30)])]
    idx = KnnIndex().fit(a)
    F = idx.features(b, 5)
    b2 = b.copy()
    b2["brier_improvement"] = 5.0
    assert np.allclose(F, KnnIndex().fit(a).features(b2, 5))


def test_pca_block_is_fitted_on_training_rows_only():
    t = _toy(seed=3)
    tr, other = t.iloc[:100], t.iloc[100:]
    blk = E.EmbBlock(field="question", k=4).fit(tr)
    Z = blk.transform(other)
    blk2 = E.EmbBlock(field="question", k=4).fit(tr)
    assert np.allclose(Z, blk2.transform(other))
    assert np.allclose(blk.transform(tr).mean(0), 0, atol=1e-8)    # centring and scaling from tr


def test_twin_has_no_embedding_but_keeps_missing_indicator():
    t = _toy(seed=4)
    t.loc[t.index[:5], "direct_response_text"] = ""
    twin = P1EmbLogit(field="response", k_grid=(0,), C_grid=(0.1,)).fit(t)
    assert twin.n_features_ == 8 and twin.chosen_["k"] == 0        # F0 (7 columns) + missing indicator
    text = P1EmbLogit(field="response", k_grid=(4,), C_grid=(0.1,)).fit(t)
    assert text.n_features_ == 8 + 4
