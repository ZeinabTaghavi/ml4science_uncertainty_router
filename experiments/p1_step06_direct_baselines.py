"""Step 6: direct-target baselines on the same no-market inputs (does the P1 structure help?).

python experiments/p1_step06_direct_baselines.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.p1_common import OUT, evaluate_all, table, hide_api_notices  # noqa: E402
from methods.p1_dt_gbm import DirectGBM  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.p1_dt_ridge import DirectRidgeDelta  # noqa: E402

STEP = "step06"
CANDIDATES = {
    "p1_dt_ridge_a30": lambda: DirectRidgeDelta(alpha=30.0),
    "p1_dt_ridge_a300": lambda: DirectRidgeDelta(alpha=300.0),
    "p1_dt_ridge_a30_noextra": lambda: DirectRidgeDelta(alpha=30.0, extra=False),
    "p1_dt_logit_C0.1": lambda: DirectLogitHelp(C=0.1),
    "p1_dt_logit_C0.01": lambda: DirectLogitHelp(C=0.01),
    "p1_dt_gbm_delta": lambda: DirectGBM(target="delta"),
    "p1_dt_gbm_help": lambda: DirectGBM(target="help"),
    "p1_dt_gbm_delta_noextra": lambda: DirectGBM(target="delta", extra=False),
}
if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = [evaluate_all(k, f, step=STEP, notes="direct-target baseline, no market") for k, f in CANDIDATES.items()]
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)
