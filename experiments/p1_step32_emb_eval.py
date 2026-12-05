"""Round 7 (secondary, text), R7 Step 4: do frozen text embeddings add routing value? Train only.

python experiments/p1_step32_emb_eval.py   (about 25 min, 60 processes; run p1_step30_embed.py first)
  -> outputs/p1/step32/emb_table.csv       one row per text router: vs gate and vs its no-text twin, LOPO and forward
                                           (pooled 95% question-clustered CI, per-fold mean (sd)), grouped CV with
                                           routing inside folds (seed 433, CI) and repeated CV within folds (mean (sd)
                                           over 5 seeds), Holm-adjusted p, cost per row, the decision rule
  -> outputs/p1/step32/reference_table.csv  the twins, the gate and the pre-registered blend vs the gate
  -> outputs/p1/step32/fit_gap.csv          in-sample minus LOPO Brier for every router
  -> outputs/p1/step32/routes.pkl           every route (LOPO, forward, within-fold per seed) for steps 33-34

Routers (methods/p1_emb_*.py; analysis plan fixed before any result, see the R7 Step 1-2 tab of the report):
* p1_emb_logit: F0 + PCA(k) of the question, response or question + response embedding, 2 encoders (6);
* p1_emb_exact: P1-exact on F0 with PCA(k) of the question + response embedding in y*, the routed model or both,
  2 encoders (6);
* p1_emb_knn: kNN routing-history features from the question embedding, 2 encoders (2);
* p1_emb_blend (stage 2): the text router with the best mean of LOPO and forward difference to its twin, blended
  with the gate (w by inner LOPO); selection-affected, because the base is chosen on these same results.
Each router is compared with its no-text twin (the same class with the embedding removed) and with the gate.
Grouped and repeated CV route inside each held-out fold (experiments/p1_step28_within_fold.py), never across folds.
Holm families: the text routers x {LOPO, forward}, separately against the gate and against the twin; within-fold
grouped CV: the text routers (one test each, per reference).
Every run is logged to results/experiments.csv (owner zeinab; notes start with "secondary: text embeddings").
"""
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router_harness as H  # noqa: E402
from experiments.p1_common import (OUT, OWNER, api_notices_hidden, load_train, log_diagnostic, log_skips_hidden,  # noqa: E402
                                   p_from_ci, visible)
from experiments.p1_stats import holm, row_brier  # noqa: E402
from experiments.p1_step28_within_fold import SEEDS, fold_quotas, route_within_folds  # noqa: E402
from methods.p1_emb_blend import P1EmbBlend  # noqa: E402
from methods.p1_emb_exact import P1EmbExact  # noqa: E402
from methods.p1_emb_knn import P1EmbKNN  # noqa: E402
from methods.p1_emb_logit import P1EmbLogit  # noqa: E402
from methods.p1_tuned_blend import P1TunedBlend  # noqa: E402
from methods.uncertainty_gate import UncertaintyGate  # noqa: E402

STEP = "step32"
NOTES = "secondary: text embeddings (R7), frozen encoder"
ENCODERS = ("minilm", "bge")
FIELDS = ("question", "response", "qr")
PLACES = ("ystar", "routed", "both")
SPEC: dict = {}          # name -> (class, kwargs); filled by specs()


def specs() -> dict:
    """Router name -> (class, kwargs, twin name or None). Twins are the same class with the embedding removed."""
    s = {"twin_logit_question": (P1EmbLogit, dict(field="question", k_grid=(0,)), None),
         "twin_logit_response": (P1EmbLogit, dict(field="response", k_grid=(0,)), None),
         "twin_logit_qr": (P1EmbLogit, dict(field="qr", k_grid=(0,)), None),
         "twin_knn": (P1EmbKNN, dict(use_knn=False), None)}
    for w in PLACES:
        s[f"twin_exact_{w}"] = (P1EmbExact, dict(where=w, k_grid=(0,)), None)
    for e in ENCODERS:
        for f in FIELDS:
            s[f"emb_logit_{e}_{f}"] = (P1EmbLogit, dict(encoder=e, field=f), f"twin_logit_{f}")
        for w in PLACES:
            s[f"emb_exact_{e}_{w}"] = (P1EmbExact, dict(encoder=e, field="qr", where=w), f"twin_exact_{w}")
        s[f"emb_knn_{e}"] = (P1EmbKNN, dict(encoder=e), "twin_knn")
    s["uncertainty_gate_policy"] = (UncertaintyGate, {}, None)
    s["p1_tuned_blend_exact_lopo"] = (P1TunedBlend, dict(base="exact", inner="lopo"), None)
    return s


def blend_specs(base_name: str) -> dict:
    """Stage 2: the chosen text router blended with the gate, and the same blend of its twin."""
    cls, kw, twin = SPEC[base_name]
    tag = {P1EmbLogit: "logit", P1EmbExact: "exact", P1EmbKNN: "knn"}
    _, tkw, _ = SPEC[twin]
    return {f"emb_blend[{base_name}]": (P1EmbBlend, dict(base=tag[cls], base_kw=tuple(kw.items())),
                                        f"twin_blend[{twin}]"),
            f"twin_blend[{twin}]": (P1EmbBlend, dict(base=tag[cls], base_kw=tuple(tkw.items())), None)}


def factory(name):
    """Zero-argument factory of router ``name``."""
    cls, kw, _ = SPEC[name]
    return lambda: cls(**kw)


def run_job(job) -> dict:
    """One (router, scheme) evaluation: 'lopo', 'fwd', 'in-sample' or 'cv-<seed>' (both routing rules)."""
    name, kind = job
    train = load_train()
    with api_notices_hidden():
        if kind == "lopo":
            r = H.cross_validate_lopo(factory(name), train, n_boot=1000)
            return {"name": name, "kind": kind, "route": r["route"], "summary": r["summary"], "folds": r["folds"]}
        if kind == "fwd":
            r = H.cross_validate_forward(factory(name), train, n_boot=1000)
            return {"name": name, "kind": kind, "route": r["route"], "rows": r["rows"], "summary": r["summary"],
                    "folds": r["folds"]}
        if kind == "in-sample":
            m = factory(name)().fit(visible(train))
            return {"name": name, "kind": kind, "route": H.route_top_fraction(train, m.score(H.strip_outcomes(train))),
                    "chosen": getattr(m, "chosen_", None), "w": getattr(m, "w_", None)}
        seed = int(kind.split("-")[1])
        folds = H.make_folds(train, seed=seed)
        r = H.cross_validate(factory(name), train, folds=folds, n_boot=200 if seed != H.SEED else 1000, fold_seed=seed)
        within = route_within_folds(train, r["oof_scores"], folds, fold_quotas(train, folds))
        return {"name": name, "kind": kind, "route": within, "harness_route": r["route"], "summary": r["summary"],
                "folds": folds}


def run_all(names, processes=60) -> dict:
    """Run every job of ``names``; returns {(name, kind): result}."""
    kinds = ["lopo", "fwd", "in-sample"] + [f"cv-{s}" for s in SEEDS]
    jobs = [(n, k) for n in names for k in kinds]
    with get_context("fork").Pool(min(processes, len(jobs))) as pool:
        res = pool.map(run_job, jobs, chunksize=1)
    return {(r["name"], r["kind"]): r for r in res}


def log_runs(runs, names, train) -> None:
    """Append the LOPO, forward and grouped-CV (harness rule, seed 433) rows, and the within-fold diagnostics."""
    groups = train["split_group_id"].to_numpy()
    for n in names:
        for kind, label in (("cv-433", ""), ("lopo", " [LOPO]"), ("fwd", " [forward]")):
            with log_skips_hidden():
                H.log_result(n, OWNER, runs[(n, kind)]["summary"], notes=f"{NOTES}; {STEP}{label}; encoding=primary")
        for s in SEEDS:
            r = runs[(n, f"cv-{s}")]
            mine = row_brier(train, r["route"])
            gate = row_brier(train, _within_gate(train, r["folds"]))
            est, lo, hi = H.paired_diff_ci(mine, gate, groups, 1000 if s == H.SEED else 200, H.SEED)
            log_diagnostic(n, STEP, f"cv-within-s{s}", brier=float(mine.mean()), vs_gate=(est, lo, hi),
                           notes=f"{NOTES}; grouped CV with routing inside each held-out fold")


def _within_gate(train, folds):
    """The gate routed inside the folds of one split (same quotas as the routers)."""
    return route_within_folds(train, train["direct_uncertainty"].to_numpy(float), folds, fold_quotas(train, folds))


def compare(runs, a, b, train, kind) -> tuple:
    """(est, lo, hi, per-fold mean, per-fold sd) of router a minus reference b in scheme ``kind``.

    ``b`` is a router name or "gate". LOPO / forward: harness routes; 'cv-<seed>': within-fold routes.
    """
    ra = runs[(a, kind)]
    rows = ra.get("rows", np.arange(len(train)))
    sub = train.iloc[rows]
    if b == "gate":
        rb = (_within_gate(train, ra["folds"]) if kind.startswith("cv-")
              else H.route_top_fraction(sub, sub["direct_uncertainty"]))
    else:
        rb = runs[(b, kind)]["route"]
    da, db = row_brier(sub, ra["route"]), row_brier(sub, rb)
    est, lo, hi = H.paired_diff_ci(da, db, sub["split_group_id"].to_numpy(),
                                   200 if kind.startswith("cv-") and kind != f"cv-{H.SEED}" else 1000, H.SEED)
    pos = {r: i for i, r in enumerate(rows)}
    per = [np.mean([da[pos[i]] - db[pos[i]] for i in va if i in pos]) for _, va in ra["folds"]]
    per = [p for p in per if np.isfinite(p)]
    return est, lo, hi, float(np.mean(per)), float(np.std(per, ddof=1))


def _f(ci):
    return f"{ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]"


def summarise(runs, names, train) -> pd.DataFrame:
    """One row per router: vs gate and vs twin in every scheme; Holm over the text routers per reference."""
    rows = []
    for n in names:
        twin = SPEC[n][2]
        row = {"router": n, "twin": twin or ""}
        for ref in ("gate", "twin"):
            b = "gate" if ref == "gate" else twin
            if b is None:
                continue
            for kind, lab in (("lopo", "LOPO"), ("fwd", "FWD")):
                est, lo, hi, m, sd = compare(runs, n, b, train, kind)
                row.update({f"{lab} vs {ref}": _f((est, lo, hi)), f"{lab} vs {ref} est": est,
                            f"{lab} vs {ref} lo": lo, f"{lab} vs {ref} hi": hi,
                            f"{lab} folds vs {ref}": f"{m:+.4f} ({sd:.4f})", f"p {lab} vs {ref}": p_from_ci((est, lo, hi))})
            est, lo, hi, _, _ = compare(runs, n, b, train, f"cv-{H.SEED}")
            row.update({f"CV within vs {ref}": _f((est, lo, hi)), f"p CV within vs {ref}": p_from_ci((est, lo, hi))})
            rep = [compare(runs, n, b, train, f"cv-{s}")[0] for s in SEEDS if s != H.SEED]
            row.update({f"rep within vs {ref}": f"{np.mean(rep):+.4f} ({np.std(rep, ddof=1):.4f})",
                        f"rep within vs {ref} mean": float(np.mean(rep))})
        s = runs[(n, "lopo")]["summary"]
        row.update({"agent $/row (LOPO)": s["agent_cost"], "route rate (LOPO)": s["route_rate"],
                    "LOPO Brier": s["brier"]})
        rows.append(row)
    return pd.DataFrame(rows)


def add_holm(t: pd.DataFrame, text: pd.Series) -> pd.DataFrame:
    """Holm over the text routers: {LOPO, forward} per reference, and the within-fold grouped CV per reference."""
    t = t.copy()
    for ref in ("gate", "twin"):
        cols = [f"p LOPO vs {ref}", f"p FWD vs {ref}"]
        if cols[0] not in t:
            continue
        p = t.loc[text, cols].to_numpy().T.ravel()
        adj = holm(p)
        n = int(text.sum())
        t.loc[text, f"p_holm LOPO vs {ref}"], t.loc[text, f"p_holm FWD vs {ref}"] = adj[:n], adj[n:]
        t.loc[text, f"p_holm CV within vs {ref}"] = holm(t.loc[text, f"p CV within vs {ref}"].to_numpy())
    return t


def decision(t: pd.DataFrame) -> pd.Series:
    """Rules 1-2 of the pre-registered decision rule (rule 3 is the leakage audit, step 34)."""
    r1 = ((t["LOPO vs gate est"] < 0) & (t["LOPO vs twin est"] < 0) & (t["FWD vs gate est"] < 0) &
          (t["FWD vs twin est"] < 0) & (t["FWD vs gate hi"] < 0) & (t["FWD vs twin hi"] < 0))
    r2 = t["rep within vs gate mean"] <= 0
    return r1 & r2


def fit_gap(runs, names, train) -> pd.DataFrame:
    """In-sample Brier (fit and route all train) minus LOPO Brier, with the inner choices of the in-sample fit."""
    out = []
    for n in names:
        ins = float(row_brier(train, runs[(n, "in-sample")]["route"]).mean())
        lopo = float(row_brier(train, runs[(n, "lopo")]["route"]).mean())
        out.append({"router": n, "in-sample Brier": ins, "LOPO Brier": lopo, "gap (in - LOPO)": ins - lopo,
                    "in-sample choice": str(runs[(n, "in-sample")]["chosen"] or ""),
                    "blend w": runs[(n, "in-sample")]["w"]})
    return pd.DataFrame(out)


if __name__ == "__main__":
    SPEC.update(specs())
    train = load_train()
    out = OUT / STEP
    out.mkdir(parents=True, exist_ok=True)
    names = list(SPEC)
    runs = run_all(names)
    text = [n for n in names if n.startswith("emb_")]
    t1 = summarise(runs, text, train)
    t1["score"] = (t1["LOPO vs twin est"] + t1["FWD vs twin est"]) / 2
    base = t1.sort_values("score").iloc[0]["router"]
    print("stage 2 base (best mean of LOPO and forward vs twin):", base, flush=True)
    SPEC.update(blend_specs(base))
    new = list(blend_specs(base))
    runs.update(run_all(new, processes=len(new) * 9))
    names += new
    log_runs(runs, names, train)
    text = [n for n in names if n.startswith("emb_")]
    t = summarise(runs, text, train)
    t = add_holm(t, pd.Series(True, index=t.index))
    t["robust (rules 1-2)"] = decision(t)
    t["stage-2 base"] = t["router"] == base
    t.to_csv(out / "emb_table.csv", index=False)
    ref = summarise(runs, [n for n in names if not n.startswith("emb_")], train)
    ref.to_csv(out / "reference_table.csv", index=False)
    fit_gap(runs, names, train).to_csv(out / "fit_gap.csv", index=False)
    with open(out / "routes.pkl", "wb") as fh:
        pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != "summary"} for k, v in runs.items()}, fh)
    pd.set_option("display.width", 250)
    print(t[["router", "LOPO vs gate", "FWD vs gate", "LOPO vs twin", "FWD vs twin", "rep within vs gate",
             "rep within vs twin", "p_holm LOPO vs twin", "p_holm FWD vs twin", "robust (rules 1-2)"]].to_string())
    print(ref[["router", "LOPO vs gate", "FWD vs gate", "CV within vs gate", "rep within vs gate"]].to_string())
