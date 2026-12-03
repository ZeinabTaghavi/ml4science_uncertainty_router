"""Round 2, R2 Step 6: learning curve (under- / overfitting check by training-set size; train only).

python experiments/p1_step23_learning_curve.py   -> outputs/p1/step23/learning_curve.csv   (a few minutes)

Leave-one-date-partition-out, but each training fold keeps only a random share s of its QUESTIONS
(s = 0.25, 0.5, 0.75, 1; 5 subsample seeds for s < 1). The held-out partition is always scored in full and routed
with the harness rule (top 20% per model x date block). Fit and score views are the harness views (no outcomes,
no market, no is_augmented at scoring). If a method's gap to the gate still shrinks at s = 1, more data would
help (underfitting by data size); a flat curve means the data, not the model size, limits it.
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, load_train, visible  # noqa: E402
from experiments.p1_stats import cluster_boot, row_brier  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

STEP = "step23"
SHARES = (0.25, 0.5, 0.75, 1.0)
METHODS = {"pre-registered blend": lambda: P1TunedBlend(base="exact", inner="lopo"),
           "fe_logit_F0": lambda: FEDirect("logit", "F0"),
           "shifted gate (bagged)": lambda: P1ShiftedGate(bags=50)}


def subsample_questions(frame, share, seed) -> pd.DataFrame:
    """Keep a random ``share`` of the questions of ``frame`` (all rows of a kept question)."""
    if share >= 1:
        return frame
    q = frame["split_group_id"].unique()
    keep = np.random.default_rng(seed).choice(q, size=max(2, int(round(share * len(q)))), replace=False)
    return frame[frame["split_group_id"].isin(keep)]


def lopo_route(factory, train, share, seed) -> np.ndarray:
    """Pooled LOPO routing decision of one method with subsampled training folds."""
    parts = train["date_partition"].to_numpy()
    score = np.zeros(len(train))
    for p in sorted(set(parts)):
        fit_frame = subsample_questions(train[parts != p], share, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = factory().fit(visible(fit_frame))
        score[parts == p] = m.score(H.strip_outcomes(train[parts == p]))
    return H.route_top_fraction(train, score)


def curve(train) -> pd.DataFrame:
    """Method minus gate (pooled LOPO Brier, 95% question-clustered CI) for each method and training share."""
    gate = row_brier(train, H.route_top_fraction(train, train["direct_uncertainty"]))
    rows = []
    for name, factory in METHODS.items():
        for share in SHARES:
            for seed in (range(5) if share < 1 else [0]):
                diff = row_brier(train, lopo_route(factory, train, share, seed)) - gate
                f = train.assign(_d=diff)
                est, lo, hi = cluster_boot(f, lambda x: x["_d"].mean(), n_boot=500)
                rows.append({"method": name, "share": share, "seed": seed, "vs_gate": est, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = curve(load_train())
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "learning_curve.csv", index=False)
    print(t.groupby(["method", "share"])["vs_gate"].agg(["mean", "std", "count"]).round(4).to_string())
