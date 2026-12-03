"""Step 5: blend of P1 and the uncertainty gate with the weight chosen by nested time-aware CV inside fit().

python experiments/p1_step05_tuned_blend.py
The fixed-w rows are a transparency curve (outer CV of every w); the honest numbers are the nested ones.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, evaluate_all, load_train, table, visible, hide_api_notices  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402

STEP = "step05"
if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = []
    for base in ("plugin", "exact"):
        for inner in ("forward", "lopo"):
            outs.append(evaluate_all(f"p1_tuned_blend_{base}_{inner}", lambda b=base, i=inner: P1TunedBlend(base=b, inner=i),
                                     step=STEP, keep_scores=True,
                                     notes=f"blend weight chosen by inner {inner} CV inside fit(); base={base}"))
    # chosen inner weights per outer fold (for the doc)
    train = load_train()
    chosen = []
    for o in outs:
        b, i = o["name"].split("_")[3:5]
        for scheme, folds in (("cv", H.make_folds(train)),
                              ("fwd", o["_runs"]["fwd"]["folds"]), ("lopo", o["_runs"]["lopo"]["folds"])):
            ws = [P1TunedBlend(base=b, inner=i).fit(visible(train.iloc[tr])).w_ for tr, _ in folds]
            chosen.append({"method": o["name"], "scheme": scheme, "w per outer fold": ws})
    print(pd.DataFrame(chosen).to_string())
    pd.DataFrame(chosen).to_csv(OUT / STEP / "chosen_w.csv", index=False)
    curve = []
    for base in ("plugin", "exact"):
        for w in np.round(np.linspace(0, 1, 11), 2):
            o = evaluate_all(f"p1_fixed_blend_{base}_w{w:g}", lambda b=base, w=w: P1TunedBlend(base=b, fixed_w=w),
                             step=STEP, repeated=False, notes=f"transparency curve: fixed w={w} (not a selection)")
            curve.append(o)
    print(table(outs).to_string())
    ct = table(curve)
    print(ct.to_string())
    table(outs).to_csv(OUT / STEP / "routing.csv", index=False)
    ct.to_csv(OUT / STEP / "fixed_w_curve.csv", index=False)
