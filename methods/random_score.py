"""Sanity-check method: random scores. Its Brier should match the matched-random baseline on average."""
import hashlib

import numpy as np

from router_harness import SEED, RouterMethod


def _row_hash_uniform(row_id, seed: int) -> np.ndarray:
    """Deterministic pseudo-random number in [0, 1) per row, from (seed, row_id) only."""
    digest = lambda r: int.from_bytes(hashlib.blake2b(f"{seed}:{r}".encode(), digest_size=8).digest(), "little")  # noqa: E731
    bits = np.array([digest(r) for r in row_id], dtype=np.uint64) >> np.uint64(11)
    return bits.astype(np.float64) / 2.0 ** 53


class RandomScore(RouterMethod):
    """score = pseudo-random number derived from ``(seed, row_id)``.

    The score of a row does not depend on which other rows are scored or on the fold, so cross-fold
    ranking behaves like one global random draw. Use it to check that the pipeline has no hidden advantage.
    """

    name = "random_score"

    def __init__(self, seed: int = SEED):
        self.seed = seed

    def fit(self, frame):
        return self

    def score(self, frame):
        return _row_hash_uniform(frame["row_id"].to_numpy(), self.seed)
