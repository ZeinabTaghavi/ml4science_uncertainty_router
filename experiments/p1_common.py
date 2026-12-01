"""Shared evaluation helper for the P1 experiments (train only; never touches validation).

``evaluate_all`` runs grouped CV, LOPO, forward chaining and repeated CV through ``router_harness``,
logs the CV / LOPO / forward rows to ``results/experiments.csv`` (owner ``zeinab``) and saves a JSON
summary under ``outputs/p1/`` (git-ignored) so that the report tables can be rebuilt from disk.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import router_harness as H  # noqa: E402

OWNER = "zeinab"
OUT = ROOT / "outputs" / "p1"
SCHEMES = ("cv", "lopo", "fwd")


def visible(frame: pd.DataFrame, use_market: bool = False) -> pd.DataFrame:
    """Exactly the frame the harness hands to ``fit()``: no ``is_augmented`` and, unless ``use_market``,
    no market columns (``H.EXCLUDED_FEATURES``, ``H.MARKET_FEATURES``). Use ``H.strip_outcomes`` for score frames."""
    return H._fit_view(frame, use_market)


def load_train(encoding: str = "primary") -> pd.DataFrame:
    train, _, _ = H.load_data(ROOT / "data")
    return H.paper_encoding_view(train) if encoding == "paper" else train


def _scheme_row(res: dict) -> dict:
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


def evaluate_all(name: str, factory, *, use_market: bool = False, encoding: str = "primary",
                 notes: str = "", step: str = "misc", log: bool = True, n_boot: int = 1000,
                 repeated: bool = True, fraction: float = H.PRIMARY_FRACTION, keep_scores: bool = False) -> dict:
    """Run CV, LOPO, forward and (optionally) repeated CV for one method factory; log and save."""
    train = load_train(encoding)
    tag = name + ("_mkt" if use_market else "") + ("_paper" if encoding == "paper" else "")
    kw = dict(fraction=fraction, n_boot=n_boot, use_market=use_market)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = {"cv": H.cross_validate(factory, train, **kw),
                "lopo": H.cross_validate_lopo(factory, train, **kw),
                "fwd": H.cross_validate_forward(factory, train, **kw)}
        rep = H.repeated_cv(factory, train, seeds=range(5), fraction=fraction, use_market=use_market) if repeated else None
    out = {"name": tag, "use_market": use_market, "encoding": encoding, "fraction": fraction,
           **{k: _scheme_row(v) for k, v in runs.items()}}
    if rep is not None:
        out["rep"] = {k: rep[k] for k in ("brier_mean", "brier_sd", "vs_gate_mean", "vs_gate_sd",
                                         "vs_direct_mean", "vs_direct_sd")}
    if log:
        label = {"cv": "", "lopo": " [LOPO]", "fwd": " [forward]"}
        rep_note = (f" repeatedCV vs_gate {rep['vs_gate_mean']:+.4f} (sd {rep['vs_gate_sd']:.4f})"
                    if rep is not None else "")
        for k, r in runs.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                H.log_result(tag, OWNER, r["summary"],
                             notes=f"{step}{label[k]}; encoding={encoding}; {notes}" + (rep_note if k == "cv" else ""))
    if keep_scores:
        out["_runs"] = runs
    path = OUT / step
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{tag}.json").write_text(json.dumps({k: v for k, v in out.items() if not k.startswith("_")},
                                                 indent=1, default=float))
    return out


def fmt(ci, d: int = 4) -> str:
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


def table(outs: list[dict]) -> pd.DataFrame:
    rows = []
    for o in outs:
        rows.append({"method": o["name"], "CV Brier": o["cv"]["brier"],
                     "CV vs gate": fmt(o["cv"]["vs_uncertainty_gate"]),
                     "LOPO vs gate": fmt(o["lopo"]["vs_uncertainty_gate"]),
                     "FWD vs gate": fmt(o["fwd"]["vs_uncertainty_gate"]),
                     "CV vs direct": fmt(o["cv"]["vs_always_direct"]),
                     "rep vs gate": (f"{o['rep']['vs_gate_mean']:+.4f} ({o['rep']['vs_gate_sd']:.4f})" if "rep" in o else ""),
                     "robust": robust(o)})
    return pd.DataFrame(rows)
