"""Reference method: route the most uncertain forecasts (the course's fixed baseline)."""
import numpy as np

from router_harness import RouterMethod


class UncertaintyGate(RouterMethod):
    """score = direct_uncertainty (1 - |2p - 1|); nothing is learned.

    Through the harness this must reproduce the ``uncertainty_top20`` baseline exactly.
    """

    name = "uncertainty_gate"

    def fit(self, frame):
        return self

    def score(self, frame):
        return frame["direct_uncertainty"].to_numpy(dtype=float)
