"""Round 7 (secondary, text), R7 Step 5: leakage audit of the selected text router (train only).

python experiments/p1_step34_emb_audit.py   (about 3 min; run p1_step32_emb_eval.py first)
  -> outputs/p1/step34/top_changed.csv    the 20 training rows whose routing changed most when text was added
                                          (LOPO out-of-fold scores of the text router and its twin, as percentiles
                                          within the LLM x date block), with the question, the first 300 characters
                                          of the response, Delta and the look-ahead flags
  -> outputs/p1/step34/flags_all.csv      the same flags for every training row (base rate)
  -> outputs/p1/step34/rerun.csv          text minus twin and minus gate, LOPO and forward, when the flagged rows
                                          are removed from every training fold (both routers; scoring is unchanged)

Look-ahead heuristics (text only, never outcomes): (a) a date in the response later than the row's date_partition
that does not also appear in the question (questions name their own resolution dates); (b) phrases that report an
outcome as known: "has already", "was announced", "resolved", "has been announced", "officially", "it was
confirmed", "already happened", "final result", "the winner was", "won the". These are crude: an LLM with web search
may legitimately report events before the question date. The audit asks whether flagged rows are over-represented
among the rows that text changes most, and whether the text-vs-twin difference survives removing them.
"""
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import OUT, api_notices_hidden, load_train, log_diagnostic  # noqa: E402
from experiments.p1_stats import row_brier  # noqa: E402
from experiments.p1_step32_emb_eval import NOTES, SPEC, specs  # noqa: E402
from experiments.p1_step33_emb_detail import selected  # noqa: E402
from router_harness import RouterMethod  # noqa: E402

STEP = "step34"
PHRASES = ("has already", "was announced", "resolved", "has been announced", "officially", "it was confirmed",
           "already happened", "final result", "the winner was", "won the")
MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
DATE_RES = [re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b"),
            re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d\d)\b", re.I),
            re.compile(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r"),?\s+(20\d\d)\b", re.I)]


def dates_in(text: str) -> set:
    """Explicit calendar dates (YYYY-MM-DD, 'Month D, YYYY', 'D Month YYYY') in ``text`` as pd.Timestamps."""
    out = set()
    for k, rx in enumerate(DATE_RES):
        for m in rx.finditer(text or ""):
            g = m.groups()
            try:
                if k == 0:
                    y, mo, d = int(g[0]), int(g[1]), int(g[2])
                elif k == 1:
                    y, mo, d = int(g[2]), MONTHS[g[0].lower()], int(g[1])
                else:
                    y, mo, d = int(g[2]), MONTHS[g[1].lower()], int(g[0])
                out.add(pd.Timestamp(y, mo, d))
            except (ValueError, KeyError):
                continue
    return out


def flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Look-ahead flags per row (text and date_partition only)."""
    rows = []
    for q, r, part in zip(frame["question"].fillna(""), frame["direct_response_text"].fillna(""),
                          frame["date_partition"]):
        t0 = pd.Timestamp(str(part)[:10])
        later = sorted(d for d in dates_in(r) - dates_in(q) if d > t0)
        low = r.lower()
        hits = [p for p in PHRASES if p in low]
        rows.append({"later_dates": "; ".join(d.strftime("%Y-%m-%d") for d in later[:5]),
                     "phrases": "; ".join(hits), "flag_date": bool(later), "flag_phrase": bool(hits),
                     "suspicious": bool(later) or bool(hits)})
    return pd.DataFrame(rows, index=frame.index)


def lopo_scores(factory, train) -> np.ndarray:
    """LOPO out-of-fold scores (harness folds and views)."""
    with api_notices_hidden():
        return H.cross_validate_lopo(factory, train, n_boot=10)["oof_scores"]


def block_pct(train, s) -> np.ndarray:
    """Percentile rank of each score inside its LLM x date block."""
    return pd.Series(s).groupby([train["model"].to_numpy(), train["date_partition"].to_numpy()]).rank(pct=True).to_numpy()


class DropRows(RouterMethod):
    """Fit ``inner`` without the training rows whose row_id is in ``drop`` (outcome-free text flags)."""

    name = "drop_rows"

    def __init__(self, inner, drop):
        self.inner, self.drop = inner, frozenset(drop)

    def fit(self, frame):
        """Fit the inner router on ``frame`` without the dropped rows."""
        self.m_ = self.inner().fit(frame[~frame["row_id"].isin(self.drop)])
        return self

    def score(self, frame):
        """Scores of the inner router (no row is dropped at scoring time)."""
        return self.m_.score(frame)


def rerun(train, text, twin, drop, label) -> list[dict]:
    """Text minus twin and minus gate (LOPO, forward) with ``drop`` removed from every training fold."""
    out = []
    for scheme, cv in (("LOPO", H.cross_validate_lopo), ("FWD", H.cross_validate_forward)):
        with api_notices_hidden():
            ra = cv(lambda: DropRows(lambda: SPEC[text][0](**SPEC[text][1]), drop), train, n_boot=10)
            rb = cv(lambda: DropRows(lambda: SPEC[twin][0](**SPEC[twin][1]), drop), train, n_boot=10)
        rows = ra.get("rows", np.arange(len(train)))
        sub = train.iloc[rows]
        da, db = row_brier(sub, ra["route"]), row_brier(sub, rb["route"])
        dg = row_brier(sub, H.route_top_fraction(sub, sub["direct_uncertainty"]))
        g = sub["split_group_id"].to_numpy()
        vt, vg = H.paired_diff_ci(da, db, g, 1000, H.SEED), H.paired_diff_ci(da, dg, g, 1000, H.SEED)
        out.append({"training rows removed": label, "n removed": len(drop), "scheme": scheme,
                    "text - twin": vt[0], "lo": vt[1], "hi": vt[2], "text - gate": vg[0], "gate lo": vg[1],
                    "gate hi": vg[2]})
        log_diagnostic(text, STEP, f"{scheme.lower()}-drop-{label}", float(da.mean()), vg,
                       notes=f"{NOTES}; leakage audit: flagged rows removed from training", vs_twin=vt[0])
    return out


if __name__ == "__main__":
    SPEC.update(specs())
    train = load_train()
    text, twin, _, _ = selected()
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    fl = flags(train)
    fl.assign(row_id=train["row_id"].to_numpy()).to_csv(out / "flags_all.csv", index=False)
    st = lopo_scores(lambda: SPEC[text][0](**SPEC[text][1]), train)
    sw = lopo_scores(lambda: SPEC[twin][0](**SPEC[twin][1]), train)
    rt, rw = H.route_top_fraction(train, st), H.route_top_fraction(train, sw)
    change = block_pct(train, st) - block_pct(train, sw)
    d = pd.DataFrame({"row_id": train["row_id"].to_numpy(), "model": train["model"].to_numpy(),
                      "date_partition": train["date_partition"].to_numpy(), "question": train["question"].to_numpy(),
                      "response_300": train["direct_response_text"].fillna("").str[:300].to_numpy(),
                      "p_direct": train["p_direct"].to_numpy(), "Delta": train["brier_improvement"].to_numpy(),
                      "pct change (text - twin)": change, "route text": rt, "route twin": rw,
                      "flipped": rt != rw}).join(fl.reset_index(drop=True))
    top = d.assign(_a=np.abs(change)).sort_values(["flipped", "_a"], ascending=[False, False]).head(20).drop(columns="_a")
    top.to_csv(out / "top_changed.csv", index=False)
    flipped = d[d["flipped"]]
    print(f"rows whose route flips with text: {len(flipped)}; suspicious share: top-20 {top['suspicious'].mean():.2f}, "
          f"flipped {flipped['suspicious'].mean():.2f}, all train {fl['suspicious'].mean():.2f}")
    print("Delta of rows routed by text only:", d.loc[(rt == 1) & (rw == 0), "Delta"].mean().round(4),
          "| by twin only:", d.loc[(rt == 0) & (rw == 1), "Delta"].mean().round(4))
    res = []
    res += rerun(train, text, twin, set(train.loc[fl["suspicious"].to_numpy(), "row_id"]), "all flagged")
    res += rerun(train, text, twin, set(top.loc[top["suspicious"], "row_id"]), "flagged among top 20")
    r = pd.DataFrame(res)
    r.to_csv(out / "rerun.csv", index=False)
    pd.set_option("display.width", 220)
    print(top[["row_id", "model", "Delta", "pct change (text - twin)", "route text", "route twin", "later_dates",
               "phrases"]].round(3).to_string())
    print(r.round(4).to_string())
