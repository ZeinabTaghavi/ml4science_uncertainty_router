"""Uncertainty gate with an explicit rule for the unparsed 0.5 sentinel (round 3, sensitivity check).

When the direct answer cannot be parsed, p_direct is set to 0.5 (parsable_direct = 0). The gate's score
1 - |2 p - 1| then treats these rows like genuine 50% forecasts, i.e. as the most uncertain rows. This router keeps
the gate's score for every parsed row and places the sentinel rows either last (``mode="last"``: never route
a parse failure first) or first (``mode="first"``: always route it first, ahead of genuine 0.5). No parameter is
fitted, so fit() learns nothing; parsable_direct is a pre-routing column.
"""
from __future__ import annotations

import numpy as np

from router_harness import RouterMethod


class P1SentinelGate(RouterMethod):
    """Gate score with the parse-failure sentinel rows moved to the end or the front of the ranking.

    Args:
        mode: ``"last"`` or ``"first"``.
    """

    name = "p1_sentinel_gate"

    def __init__(self, mode="last"):
        self.mode = mode

    def fit(self, frame):
        """Nothing to fit (kept for the harness interface); returns self."""
        return self

    def score(self, frame):
        """Gate score 1 - |2 p - 1| in [0, 1]; sentinel rows get -1 (``last``) or 2 (``first``)."""
        p = frame["p_direct"].to_numpy(float)
        s = 1.0 - np.abs(2.0 * p - 1.0)
        sentinel = frame["parsable_direct"].to_numpy(float) == 0
        return np.where(sentinel, -1.0 if self.mode == "last" else 2.0, s)
