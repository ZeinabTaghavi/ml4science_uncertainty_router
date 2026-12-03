"""Shared evaluation helper for the P1 experiments (train only; never touches validation).

``evaluate_all`` runs grouped CV, LOPO, forward chaining and repeated CV through ``router_harness``,
logs the CV / LOPO / forward rows to ``results/experiments.csv`` (owner ``zeinab``) and saves a JSON
summary under ``outputs/p1/`` (git-ignored) so that the report tables can be rebuilt from disk.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")     # one thread per process: much faster for the small GBMs here

import json
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import router_harness as H  # noqa: E402
from experiments.p1_stats import fold_spread, holm  # noqa: E402
from methods.p1_nested_select import count_convergence_warnings  # noqa: E402
from scipy.stats import norm  # noqa: E402


def hide_api_notices() -> None:
    """Hide only library API notices (FutureWarning, DeprecationWarning, e.g. scikit-learn's announcements of
    changed defaults) for the rest of the process. ConvergenceWarnings and every other warning stay visible;
    ``evaluate_all`` also counts the ConvergenceWarnings of each method (``n_convergence_warnings``)."""
    warnings.simplefilter("ignore", FutureWarning)
    warnings.simplefilter("ignore", DeprecationWarning)


@contextmanager
def api_notices_hidden():
    """Context manager form of :func:`hide_api_notices` (the filter is restored on exit)."""
    with warnings.catch_warnings():
        hide_api_notices()
        yield


@contextmanager
def log_skips_hidden():
    """Hide only the harness notice that an identical log row already exists (a rerun appends nothing)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="log_result: identical row")
        yield


OWNER = "zeinab"
OUT = ROOT / "outputs" / "p1"
SCHEMES = ("cv", "lopo", "fwd")


def visible(frame: pd.DataFrame, use_market: bool = False) -> pd.DataFrame:
    """Exactly the frame the harness hands to ``fit()``: no ``is_augmented`` and, unless ``use_market``,
    no market columns (``H.EXCLUDED_FEATURES``, ``H.MARKET_FEATURES``). Use ``H.strip_outcomes`` for score frames.

    The harness has no public function for its fit view, so this wraps ``H._fit_view`` (the very function its
    cross-validation uses) in one place; drivers and tests call ``visible`` instead of the private name."""
    return H._fit_view(frame, use_market)


def load_train(encoding: str = "primary") -> pd.DataFrame:
    """Load the training split, optionally in the paper-encoding view.

    Args:
        encoding: "primary" returns the training frame unchanged; "paper" returns ``H.paper_encoding_view(train)``.

    Returns:
        The training DataFrame.
    """
    train, _, _ = H.load_data(ROOT / "data")
    return H.paper_encoding_view(train) if encoding == "paper" else train


def _scheme_row(res: dict) -> dict:
    """Flatten one harness result: Brier of method, direct and gate, cost, and the differences with CIs."""
    s, m = res["summary"], res["metrics"]
    out = {"brier": s["brier"], "direct": m["always_direct"]["brier"], "gate": m["uncertainty_gate"]["brier"],
           "agent_cost": s["agent_cost"], "direct_cost": m["always_direct"]["agent_cost"],
           "route_rate": s["route_rate"]}
    for k in ("vs_always_direct", "vs_uncertainty_gate", "vs_random_matched", "vs_market_gate"):
        out[k] = [s[k], s[k + "_lo"], s[k + "_hi"]]
    extra = out["agent_cost"] - out["direct_cost"]
    out["extra_cost"] = extra
    out["gain_per_extra_dollar"] = (out["direct"] - out["brier"]) / extra if extra > 0 else float("nan")
    return out


def _run_schemes(factory, train, kw, fraction, use_market, repeated):
    """Run grouped CV, LOPO, forward chaining (and repeated CV) through the harness.

    Returns:
        (runs, rep, n) with the harness results per scheme, the repeated-CV result (or None) and the number of
        scikit-learn ConvergenceWarnings raised by all fits (counted, not hidden; other warnings are re-raised).
    """
    def run():
        """Evaluate in all schemes; called inside ``count_convergence_warnings``."""
        runs = {"cv": H.cross_validate(factory, train, **kw),
                "lopo": H.cross_validate_lopo(factory, train, **kw),
                "fwd": H.cross_validate_forward(factory, train, **kw)}
        rep = H.repeated_cv(factory, train, seeds=range(5), fraction=fraction, use_market=use_market) if repeated else None
        return runs, rep
    (runs, rep), n = count_convergence_warnings(run)
    return runs, rep, n


def _log_runs(out: dict, step: str, notes: str) -> None:
    """Append the CV / LOPO / forward rows of one evaluated method to results/experiments.csv (owner zeinab)."""
    label = {"cv": "", "lopo": " [LOPO]", "fwd": " [forward]"}
    rep = out.get("rep")
    rep_note = f" repeatedCV vs_gate {rep['vs_gate_mean']:+.4f} (sd {rep['vs_gate_sd']:.4f})" if rep else ""
    for k, summary in out["_summaries"].items():
        with log_skips_hidden():
            H.log_result(out["name"], OWNER, summary,
                         notes=f"{step}{label[k]}; encoding={out['encoding']}; {notes}" + (rep_note if k == "cv" else ""))


def evaluate_all(name: str, factory, *, use_market: bool = False, encoding: str = "primary",
                 notes: str = "", step: str = "misc", log: bool = True, n_boot: int = 1000,
                 repeated: bool = True, fraction: float = H.PRIMARY_FRACTION, keep_scores: bool = False) -> dict:
    """Evaluate one method factory on TRAIN with grouped 5-fold CV, LOPO, forward chaining and 5x repeated CV.

    Args:
        name: method tag (``_mkt`` / ``_paper`` appended for secondary runs).
        factory: zero-argument callable returning a fresh unfitted method.
        log: append the CV / LOPO / forward rows to results/experiments.csv (owner zeinab).
        keep_scores: keep the raw harness results under ``_runs``.
    Returns:
        dict with per-scheme pooled differences and CIs, mean (sd) across folds (``fold``), cost, and ``rep``;
        also saved as outputs/p1/<step>/<name>.json.
    """
    train = load_train(encoding)
    tag = name + ("_mkt" if use_market else "") + ("_paper" if encoding == "paper" else "")
    runs, rep, n_conv = _run_schemes(factory, train, dict(fraction=fraction, n_boot=n_boot, use_market=use_market),
                                     fraction, use_market, repeated)
    out = {"name": tag, "use_market": use_market, "encoding": encoding, "fraction": fraction,
           "n_convergence_warnings": n_conv,
           **{k: {**_scheme_row(v), "fold": fold_spread(v, train, fraction)} for k, v in runs.items()},
           "_summaries": {k: v["summary"] for k, v in runs.items()}}
    if rep is not None:
        out["rep"] = {k: rep[k] for k in ("brier_mean", "brier_sd", "vs_gate_mean", "vs_gate_sd",
                                         "vs_direct_mean", "vs_direct_sd")}
    if log:
        _log_runs(out, step, notes)
    if keep_scores:
        out["_runs"] = runs
    path = OUT / step
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{tag}.json").write_text(json.dumps({k: v for k, v in out.items() if not k.startswith("_")},
                                                 indent=1, default=float))
    return out


_POOL_CANDIDATES: dict = {}


def _pool_worker(args):
    """Worker of ``evaluate_many``: evaluate one candidate without logging (the parent logs)."""
    key, kw = args
    return evaluate_all(key, _POOL_CANDIDATES[key], log=False, **kw)


def evaluate_many(candidates: dict, *, step: str, notes: str = "", processes: int = 8, **kw) -> list[dict]:
    """``evaluate_all`` for several candidates in parallel worker processes (fork), then log them in order.

    Logging happens only in the parent process, one method at a time, so the append-only log is never written
    concurrently. Args: ``candidates`` maps name -> factory; other keyword arguments go to ``evaluate_all``.
    Returns the outputs in the order of ``candidates``.
    """
    import multiprocessing as mp
    _POOL_CANDIDATES.clear()
    _POOL_CANDIDATES.update(candidates)
    jobs = [(k, dict(step=step, notes=notes, **kw)) for k in candidates]
    with mp.get_context("fork").Pool(min(processes, len(jobs))) as pool:
        outs = pool.map(_pool_worker, jobs)
    for o in outs:
        _log_runs(o, step, notes)
    return outs


def fmt(ci, d: int = 4) -> str:
    """Format a (estimate, lower, upper) triple as a signed string "+e [+lo, +hi]".

    Args:
        ci: sequence of three numbers (estimate, lower bound, upper bound).
        d: number of decimals.

    Returns:
        The formatted string.
    """
    return f"{ci[0]:+.{d}f} [{ci[1]:+.{d}f}, {ci[2]:+.{d}f}]"


def line(o: dict) -> str:
    """One compact text line per method (CV / LOPO / forward vs gate, repeated CV)."""
    s = (f"{o['name']:<40s} CV {o['cv']['brier']:.4f} gate {fmt(o['cv']['vs_uncertainty_gate'])} | "
         f"LOPO {fmt(o['lopo']['vs_uncertainty_gate'])} | FWD {fmt(o['fwd']['vs_uncertainty_gate'])}")
    if "rep" in o:
        s += f" | rep {o['rep']['vs_gate_mean']:+.4f} (sd {o['rep']['vs_gate_sd']:.4f})"
    return s


def robust(o: dict) -> bool:
    """'Robust' as defined for this project: point estimate ahead of the gate in CV, LOPO and forward."""
    return all(o[k]["vs_uncertainty_gate"][0] < 0 for k in SCHEMES)


def p_from_ci(ci) -> float:
    """Two-sided p-value for 'difference = 0' from a 95% bootstrap CI, normal approximation (se = width / 3.92)."""
    m, lo, hi = ci
    se = (hi - lo) / (2 * 1.959964)
    return float(2 * norm.sf(abs(m) / se)) if se > 0 else float("nan")


def _fold(o, k):
    """Mean (sd) of method minus gate across the folds of scheme ``k``, as text."""
    f = o[k].get("fold")
    return f"{f['vs_gate_mean']:+.4f} ({f['vs_gate_sd']:.4f})" if f else ""


def table(outs: list[dict]) -> pd.DataFrame:
    """One row per method. Pooled differences vs the gate with 95% CIs, mean (sd) across folds, repeated CV,
    cost, and Holm-adjusted p-values over the family (all methods in ``outs`` x {LOPO, forward})."""
    rows = []
    for o in outs:
        rows.append({"method": o["name"], "CV Brier": o["cv"]["brier"],
                     "CV vs gate": fmt(o["cv"]["vs_uncertainty_gate"]), "CV folds mean (sd)": _fold(o, "cv"),
                     "LOPO vs gate": fmt(o["lopo"]["vs_uncertainty_gate"]), "LOPO folds mean (sd)": _fold(o, "lopo"),
                     "FWD vs gate": fmt(o["fwd"]["vs_uncertainty_gate"]), "FWD folds mean (sd)": _fold(o, "fwd"),
                     "LOPO vs direct": fmt(o["lopo"]["vs_always_direct"]),
                     "rep vs gate": (f"{o['rep']['vs_gate_mean']:+.4f} ({o['rep']['vs_gate_sd']:.4f})" if "rep" in o else ""),
                     "agent $/row (LOPO)": o["lopo"]["agent_cost"], "extra $/row": o["lopo"]["extra_cost"],
                     "gain per extra $": o["lopo"]["gain_per_extra_dollar"],
                     "p LOPO": p_from_ci(o["lopo"]["vs_uncertainty_gate"]), "p FWD": p_from_ci(o["fwd"]["vs_uncertainty_gate"]),
                     "robust": robust(o), "convergence warnings": o.get("n_convergence_warnings", float("nan"))})
    t = pd.DataFrame(rows)
    adj = holm(np.r_[t["p LOPO"].to_numpy(), t["p FWD"].to_numpy()])
    t["p_holm LOPO"], t["p_holm FWD"] = adj[:len(t)], adj[len(t):]
    return t


def log_diagnostic(name: str, step: str, kind: str, brier: float = float("nan"), vs_gate=None,
                   notes: str = "", **extra) -> None:
    """Append one diagnostic row (not a CV / LOPO / forward evaluation) to results/experiments.csv (owner zeinab).

    Used for experiments that do not go through ``evaluate_all``: hyperparameter fits (step 16), in-sample fits
    (step 17) and learning-curve runs (step 23). The kind of run is stored in ``fold_seed`` so these rows can
    never be mistaken for out-of-fold results.

    Args:
        name: method tag.
        step: step tag written at the start of ``notes``.
        kind: run kind stored as ``fold_seed`` (e.g. ``"in-sample"``, ``"hparams"``, ``"lopo-sub0.5-s3"``).
        brier: mean Brier of the run (NaN if the run has none).
        vs_gate: optional (estimate, lo, hi) of method minus gate.
        notes: free text appended to the step tag.
        **extra: further values, stored as JSON in the ``extra`` column.
    """
    summary = {"fold_seed": kind, "brier": brier, **extra}
    if vs_gate is not None:
        est, lo, hi = vs_gate
        summary.update(vs_uncertainty_gate=est, vs_uncertainty_gate_lo=lo, vs_uncertainty_gate_hi=hi)
    with log_skips_hidden():
        H.log_result(name, OWNER, summary, notes=f"{step} [{kind}]; {notes}".rstrip("; "))
