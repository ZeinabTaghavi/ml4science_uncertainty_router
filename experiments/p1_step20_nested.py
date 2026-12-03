"""Round 2, R2 Step 3: fully nested selection (selection-adjusted estimate) and nested selection as a router.

python experiments/p1_step20_nested.py   -> outputs/p1/step20/nested.csv   (about 15 min, 5 processes)

methods/p1_nested_select.py chooses among candidate routers by inner LOPO inside fit(). Two selectors:
* nested_prereg_family: the 12 configurations among which the pre-registered method was chosen in round 0
  (base plug-in / exact x inner forward / LOPO x y* platt / platt_pm / spline). Its outer LOPO and forward
  results are the selection-adjusted estimate of the round-0 procedure.
* nested_round2: the pre-registered method, the gate, fe_logit_F0, fe_logit_F1 and the bagged shifted gate (the
  round-2 candidates; the tuned boosting model is left out because its nested fits take about 30 s each and it is
  not among the leading candidates); a router that decides by itself, on the training fold only, which score to use.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from experiments.p1_common import OUT, evaluate_many, load_train, table, visible  # noqa: E402  (sets OMP_NUM_THREADS first)
from experiments.p1_step14_main_table import candidates as main_candidates  # noqa: E402
from methods.p1_fe_direct import FEDirect  # noqa: E402
from methods.p1_nested_select import P1NestedSelect  # noqa: E402
from methods.p1_shifted_gate import P1ShiftedGate  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step20"


def prereg_family() -> dict:
    """The round-0 configurations of the self-tuned blend (Steps 2 and 5)."""
    return {f"{b}_{i}_{y}": (lambda b=b, i=i, y=y: P1TunedBlend(base=b, inner=i, ystar_kind=y))
            for b in ("plugin", "exact") for i in ("forward", "lopo") for y in ("platt", "platt_pm", "spline")}


def round2_family() -> dict:
    """Return the round-2 candidate routers among which ``P1NestedSelect`` chooses.

    Returns:
        Dict name -> zero-argument factory: pre-registered blend, gate, fe_logit_F0, fe_logit_F1 and the bagged
        shifted gate.
    """
    return {"prereg": lambda: P1TunedBlend(base="exact", inner="lopo"), "gate": UncertaintyGate,
            "fe_logit_F0": lambda: FEDirect("logit", "F0"), "fe_logit_F1": lambda: FEDirect("logit", "F1"),
            "shifted_gate_bagged": lambda: P1ShiftedGate(bags=50)}


def candidates() -> dict:
    """Return the nested-selection study.

    Returns:
        Dict name -> zero-argument factory: anchors plus the two nested selectors (prereg family, round 2).
    """
    keep = ("uncertainty_gate_policy", "p1_tuned_blend_exact_lopo", "fe_logit_F0")
    anchors = {k: v for k, v in main_candidates().items() if k in keep}
    return {**anchors, "nested_prereg_family": lambda: P1NestedSelect(prereg_family()),
            "nested_round2": lambda: P1NestedSelect(round2_family())}


def chosen_per_fold() -> pd.DataFrame:
    """Candidate chosen by each nested selector on every outer LOPO training fold (train only).

    Returns:
        DataFrame with columns selector, held_out, chosen.
    """
    train = load_train()
    rows = []
    for name, fam in (("nested_prereg_family", prereg_family()), ("nested_round2", round2_family())):
        for part in sorted(train["date_partition"].unique()):
            m = P1NestedSelect(fam).fit(visible(train[train["date_partition"] != part]))
            rows.append({"selector": name, "held_out": part, "chosen": m.chosen_})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    outs = evaluate_many(candidates(), step=STEP, processes=5,
                         notes="R2 step 3: selection inside fit() by inner LOPO (selection-adjusted estimate)")
    t = table(outs)
    (OUT / STEP).mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / STEP / "nested.csv", index=False)
    print(t.drop(columns=["p LOPO", "p FWD"]).round(4).to_string())
    c = chosen_per_fold()
    c.to_csv(OUT / STEP / "chosen_per_fold.csv", index=False)
    print(c.pivot(index="held_out", columns="selector", values="chosen").to_string())

