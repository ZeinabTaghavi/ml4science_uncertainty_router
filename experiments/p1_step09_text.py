"""Step 9 (SECONDARY, text): TF-IDF of question + direct response, compared with the same models without text,
plus a leakage audit of the most influential terms.

python experiments/p1_step09_text.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, evaluate_all, load_train, table, visible, hide_api_notices  # noqa: E402
from experiments.p1_step02_ystar import ystar_quality  # noqa: E402
from methods._p1_parts import YStar  # noqa: E402
from methods.p1_dt_logit import DirectLogitHelp  # noqa: E402
from methods.p1_exact import P1ExactGain  # noqa: E402
from methods.p1_text import P1TextExact, P1TextHelp, _TextYStar  # noqa: E402

STEP = "step09"
if __name__ == "__main__":
    hide_api_notices()  # FutureWarning / DeprecationWarning only
    outs = [
        evaluate_all("p1_dt_logit_C0.1_notext", lambda: DirectLogitHelp(C=0.1), step=STEP, notes="no-text twin"),
        evaluate_all("p1_text_help_C0.1", lambda: P1TextHelp(C=0.1), step=STEP, notes="SECONDARY text: question+response"),
        evaluate_all("p1_text_help_C0.1_resp", lambda: P1TextHelp(C=0.1, fields=("direct_response_text",)), step=STEP,
                     notes="SECONDARY text: response only"),
        evaluate_all("p1_text_help_C0.1_q", lambda: P1TextHelp(C=0.1, fields=("question",)), step=STEP,
                     notes="SECONDARY text: question only"),
        evaluate_all("p1_exact_platt_notext", lambda: P1ExactGain(ystar_kind="platt", ystar_C=1.0), step=STEP,
                     notes="no-text twin of p1_text_exact"),
        evaluate_all("p1_text_exact_C0.3", lambda: P1TextExact(C=0.3), step=STEP, notes="SECONDARY text in y*"),
    ]
    t = table(outs)
    print(t.to_string())
    t.to_csv(OUT / STEP / "routing.csv", index=False)

    train = load_train()
    # y* quality with and without text (out-of-fold Brier against y)
    q = {}
    for nm, kw in {"platt (no text)": None, "platt + text": "text"}.items():
        parts = train["date_partition"].to_numpy(); ps = sorted(set(parts))
        sch = {"cv": H.make_folds(train), "lopo": [(np.where(parts != p)[0], np.where(parts == p)[0]) for p in ps],
               "fwd": [(np.where(parts < p)[0], np.where(parts == p)[0]) for p in ps[3:]]}
        row = {}
        for s, folds in sch.items():
            pred = np.full(len(train), np.nan)
            for tr, va in folds:
                m = _TextYStar() if kw else YStar(kind="platt", C=1.0)
                pred[va] = m.fit(train.iloc[tr]).predict(H.strip_outcomes(train.iloc[va]))
            ok = np.isfinite(pred)
            row[s] = float(np.mean((pred[ok] - train["y"].to_numpy()[ok]) ** 2))
        q[nm] = row
    print("y* out-of-fold Brier:", q)
    # leakage audit: most influential text terms of the help model and of the y* text model (fit on all train)
    hm = P1TextHelp(C=0.1).fit(visible(train))
    pos, neg = hm.top_terms(20)
    ym = _TextYStar().fit(visible(train))
    names = ym.t_.vec_.get_feature_names_out(); coef = ym.clf_.coef_[0][-len(names):]
    o = np.argsort(coef)
    audit = {"help_model_terms_routing_helps": pos, "help_model_terms_routing_hurts": neg,
             "ystar_terms_towards_YES": [names[i] for i in o[::-1][:20]], "ystar_terms_towards_NO": [names[i] for i in o[:20]],
             "ystar_quality": q}
    for k, v in audit.items():
        print(k, v)
    pd.Series({k: str(v) for k, v in audit.items()}).to_csv(OUT / STEP / "text_audit.csv")
