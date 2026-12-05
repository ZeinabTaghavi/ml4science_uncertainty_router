"""Frozen text embeddings for the SECONDARY text analysis of P1 (R7). Not a method itself (underscore file).

The embeddings are a fixed function of the text: two frozen sentence encoders, never trained on our data, applied
once to every row of train, validation and test by ``experiments/p1_step30_embed.py`` and cached under
``outputs/p1/emb/`` (git-ignored). Because they are a fixed function of the text, precomputing them for all splits is
leakage-free; every LEARNED transformation of them (PCA, scaling, kNN index, regularisation) is fitted inside the
methods' ``fit()`` on the training fold only.

Lookup is by the SHA-1 of the text itself (not by row_id), so a method's score is a function of the row's text
only. An empty response text maps to a zero vector and the indicator ``missing = 1``.

Fields: ``question``, ``response`` (direct_response_text) and ``qr`` (question + blank line + response).
Poolings over the token embeddings of the last layer: ``mean`` (masked), ``max`` (masked) and ``cls``.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EMB_DIR = Path(__file__).resolve().parents[1] / "outputs" / "p1" / "emb"
ENCODERS = {"minilm": "sentence-transformers/all-MiniLM-L6-v2", "bge": "BAAI/bge-small-en-v1.5"}
FIELDS = ("question", "response", "qr")
POOLINGS = ("mean", "max", "cls")


def field_text(frame: pd.DataFrame, field: str) -> np.ndarray:
    """The text of ``field`` for every row (empty string for a missing response)."""
    q = frame["question"].fillna("").astype(str)
    r = frame["direct_response_text"].fillna("").astype(str)
    if field == "question":
        return q.to_numpy()
    if field == "response":
        return r.to_numpy()
    if field == "qr":
        return (q + "\n\n" + r).to_numpy()
    raise ValueError(f"unknown field {field!r}")


def text_key(text: str) -> str:
    """Cache key of one text: SHA-1 of its UTF-8 bytes."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def cache_path(encoder: str, field: str, pooling: str) -> Path:
    """Path of the cached matrix ``<encoder>_<field>_<pooling>.npy``."""
    return EMB_DIR / f"{encoder}_{field}_{pooling}.npy"


@lru_cache(maxsize=64)
def _table(encoder: str, field: str, pooling: str) -> dict:
    """Text key -> embedding vector for one cached (encoder, field, pooling)."""
    path = cache_path(encoder, field, pooling)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python experiments/p1_step30_embed.py first")
    idx = pd.read_csv(EMB_DIR / "index.csv")
    mat = np.load(path)
    return dict(zip(idx[f"key_{field}"], mat))


def embed(frame: pd.DataFrame, encoder: str = "minilm", field: str = "question", pooling: str = "mean"):
    """Cached frozen embedding of ``field`` for every row of ``frame``.

    Args:
        frame: any rows with the text columns (outcomes are never read).
        encoder, field, pooling: which cached embedding (``ENCODERS``, ``FIELDS``, ``POOLINGS``).
    Returns:
        (X, missing): X is (n, d) float; missing is 1.0 where the text is empty (then X is the zero vector).
    """
    texts = field_text(frame, field)
    tab = _table(encoder, field, pooling)
    missing = np.array([t.strip() == "" for t in texts], dtype=float)
    try:
        X = np.stack([tab[text_key(t)] for t in texts]).astype(float)
    except KeyError as err:
        raise KeyError(f"text not in the embedding cache ({encoder}, {field}, {pooling}): rerun "
                       f"experiments/p1_step30_embed.py") from err
    X[missing == 1] = 0.0
    return X, missing


def l2_normalise(X: np.ndarray) -> np.ndarray:
    """Rows scaled to unit L2 norm (zero rows stay zero). A fixed function, not a fitted statistic."""
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, n, out=np.zeros_like(X), where=n > 0)


PRIMARY_POOLING = {"minilm": "mean", "bge": "cls"}   # the pooling each encoder was trained with


class EmbBlock:
    """PCA(k) of one cached embedding, z-scored, fitted on the training frame only (inside a method's ``fit()``).

    Args:
        encoder, field: which cached embedding (``ENCODERS``, ``FIELDS``).
        pooling: ``POOLINGS`` entry, or None for the encoder's primary pooling (``PRIMARY_POOLING``).
        k: number of principal components (0 = the no-text twin: no embedding columns).
    For the ``response`` and ``qr`` fields a missing-response indicator is appended, also when k = 0: the
    indicator is a structured feature (empty response text), not text, so the twin keeps it and the
    text-vs-no-text comparison isolates the embedding.
    """

    def __init__(self, encoder="minilm", field="question", pooling=None, k=8):
        self.encoder, self.field, self.k = encoder, field, int(k)
        self.pooling = pooling or PRIMARY_POOLING[encoder]

    def _missing_col(self) -> bool:
        return self.field in ("response", "qr")

    def fit(self, frame: pd.DataFrame) -> "EmbBlock":
        """Fit the PCA (centring included) and the scaling of the components on ``frame``."""
        from sklearn.decomposition import PCA
        if self.k > 0:
            X, _ = embed(frame, self.encoder, self.field, self.pooling)
            self.pca_ = PCA(n_components=min(self.k, len(X) - 1, X.shape[1]), random_state=433).fit(X)
            Z = self.pca_.transform(X)
            self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-12
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """(n, k [+1]) z-scored components (clipped at +-5), plus the missing indicator where applicable."""
        X, missing = embed(frame, self.encoder, self.field, self.pooling)
        Z = (np.clip((self.pca_.transform(X) - self.mu_) / self.sd_, -5, 5) if self.k > 0
             else np.zeros((len(frame), 0)))
        return np.hstack([Z, missing[:, None]]) if self._missing_col() else Z

    @property
    def n_features_(self) -> int:
        """Number of output columns (components plus the missing indicator)."""
        return (self.pca_.n_components_ if self.k > 0 else 0) + int(self._missing_col())
