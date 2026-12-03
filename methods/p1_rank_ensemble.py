"""Equal-weight rank ensemble (round 4): average the ranks of several routers, with nothing selected or tuned.

The nested results of round 2 (Section 7.2 of the report) show that choosing among routers on 151 training
questions is mostly noise: the inner criterion picks a different router or configuration in almost every fold.
Averaging instead of choosing removes that selection variance. Each member is fitted on the training frame as
usual, and the distribution of its scores on the training frame is stored (an empirical CDF, fitted in fit()).
At scoring time each member's score of a row is mapped to its percentile in that training distribution, and the
percentiles are averaged with equal weights. Each row is thus scored on its own (score() is row-wise, as the
harness requires) and every statistic comes from the training frame. The members and the equal weights were fixed before this router was
evaluated (the gate plus the three learned scores that lead Tables 3 and 7: the pre-registered blend, the
logistic model on F0 and the bagged shifted gate); they are disclosed as chosen after the round-2 results.
"""
from __future__ import annotations

import numpy as np

from methods.p1_fe_direct import FEDirect
from methods.p1_shifted_gate import P1ShiftedGate
from methods.p1_tuned_blend import P1TunedBlend
from methods.uncertainty_gate import UncertaintyGate
from router_harness import RouterMethod

MEMBERS = {"gate": UncertaintyGate, "prereg": lambda: P1TunedBlend(base="exact", inner="lopo"),
           "fe_logit_F0": lambda: FEDirect("logit", "F0"), "shifted_bagged": lambda: P1ShiftedGate(bags=50)}


class P1RankEnsemble(RouterMethod):
    """Average of the members' percentile ranks (higher = route first); no parameter is chosen.

    Args:
        members: tuple of member names, keys of ``MEMBERS``.
    """

    name = "p1_rank_ensemble"

    def __init__(self, members=tuple(MEMBERS)):
        self.members = tuple(members)

    def fit(self, frame):
        """Fit every member on ``frame`` and store its sorted training scores.

        Returns:
            self, with ``models_`` (name -> fitted member) and ``train_scores_`` (name -> sorted scores).
        """
        self.models_ = {k: MEMBERS[k]().fit(frame) for k in self.members}
        self.train_scores_ = {k: np.sort(m.score(frame)) for k, m in self.models_.items()}
        return self

    def score(self, frame):
        """Mean over members of the percentile of each row's score in that member's training scores."""
        pct = []
        for k, m in self.models_.items():
            ref = self.train_scores_[k]
            s = m.score(frame)
            mid = (np.searchsorted(ref, s, side="left") + np.searchsorted(ref, s, side="right")) / 2
            pct.append(mid / len(ref))
        return np.mean(pct, axis=0)
