"""P3 step 4: does the regime idea pay off under the market-uncertainty shift? (tutorial items 2, 4, 5)

Train is 68% decisive-market rows; test is 49% *unsure*. Disagreement with the market is useless exactly in
the unsure regime (step 2: rho = -0.05 [-0.33, +0.26]), so plain train CV and a train-mix evaluation both
flatter the market gate. This script estimates what each policy would score if train's questions had the
market-uncertainty mix of validation / test, using **train outcomes only**:

1. **Shift simulation.** Resample whole questions (all 5 agent rows move together) inside three market
   regimes so that the regime mix matches the target split; apply the official per-block rule on the
   resampled frame with the *already fitted* out-of-fold scores; average the row Brier over 500 resamples.
   This changes which rows sit in a block, so it changes the routing decisions, not only the weights.
2. **Importance-weighted loss** as a cross-check (fixed decisions, reweighted rows).
3. **Unsure-market subset** (market uncertainty >= 0.3) with the P1 method next to P3, as the tutorial asks.

No validation or test outcome is read anywhere: the only extra information is the target split's *covariate*
mix. The caveat is printed with the results: this isolates the mix effect, it does not reproduce the later
periods' questions.

Run:  python experiments/p3_step04_shift.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from p3_common import load, md_table, regime_labels, row_brier          # noqa: E402
from methods import METHODS                                             # noqa: E402
import router_harness as H                                              # noqa: E402

SEED = H.SEED
N_REP = 500
OWNER = "christine"

POLICIES = {
    "always direct": None,
    "uncertainty gate": ("column", "direct_uncertainty"),
    "market gate": ("column", "direct_market_disagreement"),
    "regime_gated": ("method", "regime_gated"),
    "regime_ridge": ("method", "regime_ridge"),
    "regime_quad": ("method", "regime_quad"),
    "regime_switch": ("method", "regime_switch"),
    "regime_iw": ("method", "regime_iw"),
    "regime_pos": ("method", "regime_pos"),
    "plugin_gate_blend": ("method", "plugin_gate_blend"),
    "ridge_delta": ("method", "ridge_delta"),
}
def params_for(test_mix):
    """Fixed knobs; ``regime_iw`` gets the target split's regime mix (covariates only)."""
    return {"regime_ridge": dict(alpha=10.0), "regime_quad": dict(alpha=10.0),
            "regime_pos": dict(alpha=1.0), "ridge_delta": dict(alpha=10.0),
            "regime_switch": dict(alpha=10.0),
            "regime_iw": dict(alpha=1.0, target_mix=tuple(float(x) for x in test_mix))}


def get_scores(train, test_mix):
    """Out-of-fold scores for every learned policy (fitted on train folds only) plus the two analytic gates."""
    params = params_for(test_mix)
    out = {}
    for name, spec in POLICIES.items():
        if spec is None:
            continue
        kind, key = spec
        if kind == "column":
            out[name] = train[key].to_numpy(float)
        else:
            cls = METHODS[key]
            kw = params.get(key, {})
            r = H.cross_validate(lambda c=cls, w=kw: c(**w), train, n_boot=100, use_market=True)
            out[name] = r["oof_scores"]
    return out


def strata_counts(share, n):
    """Largest-remainder rounding so the counts sum exactly to n."""
    raw = np.array([share[q] * n for q in share])
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts))
    for i in order[: n - counts.sum()]:
        counts[i] += 1
    return counts


def simulate(train, scores, target_share, n_rep=N_REP, seed=SEED):
    """Per-policy Brier on frames whose question-level market-regime mix matches ``target_share``."""
    labels = regime_labels(train.groupby("split_group_id")["external_market_uncertainty"].first())
    keys = list(labels.cat.categories)
    idx_of = {k: np.where(labels.to_numpy() == k)[0] for k in keys}
    rows_of_q = train.groupby("split_group_id", sort=False).indices
    q_order = [q for q in train["split_group_id"].drop_duplicates()]
    counts = strata_counts({k: float(target_share[i]) for i, k in enumerate(keys)}, len(q_order))
    rng = np.random.default_rng(seed)
    res = {p: np.empty(n_rep) for p in POLICIES}
    for rep in range(n_rep):
        picked = []
        for k, c in zip(keys, counts):
            picked += list(rng.choice(idx_of[k], size=c, replace=True))
        qs = [q_order[i] for i in picked]
        pos = np.concatenate([rows_of_q[q] for q in qs])
        frame = train.iloc[pos].reset_index(drop=True)
        for name, spec in POLICIES.items():
            if spec is None:
                route = np.zeros(len(frame), dtype=int)
            else:
                route = H.route_top_fraction(frame, scores[name][pos])
            res[name][rep] = row_brier(frame, route).mean()
    return res


def share_of(frame_or_labels, keys):
    lab = frame_or_labels if isinstance(frame_or_labels, pd.Series) else regime_labels(frame_or_labels)
    return np.array([(lab == k).mean() for k in keys])


def paired(a, b):
    d = a - b
    lo, hi = np.percentile(d, [2.5, 97.5])
    return d.mean(), lo, hi


def main():
    train, validation, test = load()
    keys = list(regime_labels(train["external_market_uncertainty"]).cat.categories)

    q_lab = lambda f: regime_labels(f.groupby("split_group_id")["external_market_uncertainty"].first())
    q_shares = {s: share_of(q_lab(f), keys) for s, f in
                [("train", train), ("validation", validation), ("test", test)]}
    print("### Question-level market-regime mix (covariates only)\n")
    print(md_table(pd.DataFrame(q_shares, index=keys).T))

    scores = get_scores(train, q_shares["test"])
    scenarios = {"train-mix": q_shares["train"], "validation-mix": q_shares["validation"],
                 "test-mix": q_shares["test"]}
    sims = {s: simulate(train, scores, sh, seed=SEED + i) for i, (s, sh) in enumerate(scenarios.items())}

    print("\n### 1. Simulated Brier under each market mix (500 resamples of whole questions)\n")
    tbl = pd.DataFrame({s: {p: sims[s][p].mean() for p in POLICIES} for s in scenarios})
    tbl["test-mix vs market gate [95% CI]"] = [
        "{:+.4f} [{:+.4f}, {:+.4f}]".format(*paired(sims["test-mix"][p], sims["test-mix"]["market gate"]))
        for p in POLICIES]
    tbl["test-mix vs always direct [95% CI]"] = [
        "{:+.4f} [{:+.4f}, {:+.4f}]".format(*paired(sims["test-mix"][p], sims["test-mix"]["always direct"]))
        for p in POLICIES]
    tbl = tbl.round(4)
    print(md_table(tbl))

    print("\n### 2. Importance-weighted loss (fixed CV decisions, rows reweighted to the target mix)\n")
    g = train["split_group_id"]
    lab = regime_labels(g.map(train.groupby("split_group_id")["external_market_uncertainty"].first()))
    iw_rows = []
    for scen, split in (("validation-mix", "validation"), ("test-mix", "test")):
        w = pd.Series({k: q_shares[split][i] / q_shares["train"][i] for i, k in enumerate(keys)})
        rw = lab.map(w).to_numpy(float)
        line = {}
        for name, spec in POLICIES.items():
            if spec is None:
                rout = np.zeros(len(train), dtype=int)
            else:
                rout = H.route_top_fraction(train, scores[name])
            line[name] = float(np.average(row_brier(train, rout), weights=rw))
        iw_rows.append(pd.Series(line, name=scen))
    print(md_table(pd.DataFrame(iw_rows)))

    print("\n### 3. Unsure-market subset (market uncertainty >= 0.3); decisions from the full-train block rule\n")
    mask = (train["external_market_uncertainty"] >= 0.3).to_numpy()
    rows = []
    for name, spec in POLICIES.items():
        rout = np.zeros(len(train), dtype=int) if spec is None else H.route_top_fraction(train, scores[name])
        rows.append({"policy": name, "Brier on subset": row_brier(train, rout)[mask].mean(),
                     "rows routed here": f"{int(np.asarray(rout)[mask].sum())} of {int(mask.sum())}"})
    print(f"subset: {int(mask.sum())} rows / {train.loc[mask, 'split_group_id'].nunique()} questions\n")
    print(md_table(pd.DataFrame(rows).set_index("policy")))

    print("\nCaveat: the simulation reproduces the target **mix** of market uncertainty with train questions; "
          "it cannot reproduce the later periods' questions or difficulty. Read it as the size of the mix effect, "
          "not as a validation score.")
    return tbl


if __name__ == "__main__":
    main()
