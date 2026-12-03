"""Numbers quoted in the report that no step script saves (judge review, final report, issue 1).

python experiments/p1_report_numbers.py  -> outputs/p1/report/report_numbers.csv
* kappa and per-outcome residual variances of the P1-exact routed model (fit on all train).
* In-sample ceiling: route the top 20% per block by the in-sample mean Delta per p_direct bin (Figure 1 bins),
  pooled and per model. Optimistic (fit and scored on train); an estimate, not an upper bound.
* Validation extras for the method, the gate and the market twin: POST-HOC descriptive numbers (not in the
  pre-registered list), computed ONCE on 2026-12-01 from the routes SAVED by the single look
  (results/p1_final/validation_scores_*.csv; no refit, no rescoring, nothing chosen from them) and frozen in
  results/p1_final/validation_extras_posthoc.csv. Later runs read that file and never read validation outcomes again.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import router_harness as H  # noqa: E402
from experiments.p1_common import visible, hide_api_notices  # noqa: E402
from methods._p1_parts import P1Exact  # noqa: E402

EDGES = [0, .05, .15, .3, .45, .55, .7, .85, .95, 1.0001]


def validation_extras(validation):
    """Compute validation Brier, log loss, accuracy, rescues, harms and cost for the saved policies and the gate.

    Args:
        validation: validation frame with outcomes.

    Returns:
        Dict mapping "val_<policy>_<metric>" to its value, plus extra cost, gain per extra dollar and the cost of
        the direct baseline.
    """
    out = {}
    direct = H.evaluate_route(validation, np.zeros(len(validation)))
    pol = {"method": pd.read_csv(ROOT / "results/p1_final/validation_scores_primary.csv"),
           "market_twin": pd.read_csv(ROOT / "results/p1_final/validation_scores_market_twin.csv")}
    routes = {k: v.set_index("row_id").loc[validation["row_id"], "route"].to_numpy() for k, v in pol.items()}
    routes["gate"] = H.route_top_fraction(validation, validation["direct_uncertainty"])
    for k, r in routes.items():
        e = H.evaluate_route(validation, r)
        extra = e["agent_cost"] - direct["agent_cost"]
        for m in ("brier", "log_loss", "accuracy", "rescues", "harms", "agent_cost"):
            out[f"val_{k}_{m}"] = e[m]
        out[f"val_{k}_extra_cost"] = extra
        out[f"val_{k}_gain_per_extra_dollar"] = (direct["brier"] - e["brier"]) / extra
    out["val_direct_agent_cost"] = direct["agent_cost"]
    return out


if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    train, validation, _ = H.load_data(ROOT / "data")
    out = {}
    ex = P1Exact(ystar=dict(kind="platt", C=1.0), routed=dict(kind="shift")).fit(visible(train))
    out["kappa"] = float(ex.rg_.reg_.coef_[-1])
    out["resid_var_y0"], out["resid_var_y1"] = ex.rg_.v_[0], ex.rg_.v_[1]

    gate = H.route_top_fraction(train, train["direct_uncertainty"])
    out["train_gate_brier"] = H.evaluate_route(train, gate)["brier"]
    b = pd.cut(train["p_direct"], EDGES, right=False)
    pooled = train.groupby(b, observed=True)["delta"].transform("mean")
    out["ceiling_pooled_brier"] = H.evaluate_route(train, H.route_top_fraction(train, pooled))["brier"]
    per = train.groupby([b, train["model"]], observed=True)["delta"].transform("mean")
    out["ceiling_per_model_brier"] = H.evaluate_route(train, H.route_top_fraction(train, per))["brier"]

    frozen = ROOT / "results/p1_final/validation_extras_posthoc.csv"
    if frozen.exists():          # frozen: never re-read validation outcomes
        out.update(pd.read_csv(frozen, index_col=0).iloc[:, 0].to_dict())
    else:
        out.update(validation_extras(validation))
        pd.Series({k: v for k, v in out.items() if k.startswith("val_")}).to_csv(frozen)
    s = pd.Series(out)
    p = ROOT / "outputs/p1/report"; p.mkdir(parents=True, exist_ok=True)
    s.to_csv(p / "report_numbers.csv")
    print(s.round(4).to_string())
