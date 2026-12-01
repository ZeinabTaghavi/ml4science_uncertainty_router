"""Small helpers shared by the tutorial methods (hurdle_delta, shrunk_residual, regime_ridge).

Everything here is *stateless* and uses only the 34 columns that are also in the test file, so it is safe to
call inside ``score()``. Files starting with an underscore are not registered as methods.
"""
import numpy as np
import pandas as pd

MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]


def engineered(frame, with_model=True, with_cost=False, with_market=True):
    """Hand-made features for the tutorial methods (one row in, one row out; no statistics from other rows).

    ``with_market=False`` (PRIMARY analysis) uses no market column: agent uncertainty, p_direct, their square
    and the paper-encoding disagreement flag. ``with_market=True`` (SECONDARY) adds the market features.
    """
    d = pd.DataFrame(index=frame.index)
    p = frame["p_direct"].astype(float)
    d["u"] = frame["direct_uncertainty"].astype(float)                # 1 - |2p - 1|
    d["p"] = p
    if with_market:
        m = frame["external_market_probability"].astype(float)
        d["absd"] = frame["direct_market_disagreement"].astype(float)     # |p_direct - market|
        d["signed"] = p - m                                               # p_direct - market (sign kept)
        d["mu"] = frame["external_market_uncertainty"].astype(float)      # same formula for the market
        d["m"] = m
        d["absd_x_u"] = d["absd"] * d["u"]
        d["absd_x_mu"] = d["absd"] * d["mu"]
        d["absd_sq"] = d["absd"] ** 2
    else:
        d["u_sq"] = d["u"] ** 2
        d["enc_dis"] = frame["direct_encoding_disagreement"].astype(float)   # primary vs paper encoding differ
    if with_cost:
        d["log_cost"] = np.log1p(frame["direct_total_cost"].astype(float))
        d["tools"] = frame["direct_tool_calls"].astype(float)
        d["urls"] = frame["direct_response_url_count"].astype(float)
        d["reason"] = np.log1p(frame["direct_reasoning_tokens"].astype(float))
    if with_model:
        for name in MODELS:
            d[f"model={name}"] = (frame["model"].astype(str) == name).astype(float)
    return d


def decisive(mu, lo=0.15, hi=0.45):
    """Smooth weight in [0, 1]: 1 when the market is decisive (low uncertainty ``mu``), 0 when it is unsure.
    A 'smoothstep' between ``lo`` and ``hi``."""
    t = np.clip((np.asarray(mu, float) - lo) / (hi - lo), 0, 1)
    return 1 - t * t * (3 - 2 * t)
