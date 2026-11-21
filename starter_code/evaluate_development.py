#!/usr/bin/env python3
"""Small development-set evaluator for route/stop policies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def top_fraction_decision(frame: pd.DataFrame, score, fraction: float = 0.20) -> np.ndarray:
    """Route the top fraction within each model and temporal partition."""
    work = frame[["model", "date_partition", "row_id"]].copy()
    work["score"] = np.asarray(score, dtype=float)
    work["route"] = 0
    for _, indices in work.groupby(["model", "date_partition"], sort=False).groups.items():
        block = work.loc[list(indices)].sort_values(["score", "row_id"], ascending=[False, True])
        count = max(1, int(np.ceil(fraction * len(block))))
        work.loc[block.index[:count], "route"] = 1
    return work["route"].to_numpy(dtype=int)


def policy_metrics(frame: pd.DataFrame, route) -> dict[str, float]:
    route = np.asarray(route, dtype=int)
    chosen_p = np.where(route == 1, frame["p_routed"], frame["p_direct"])
    y = frame["y"].to_numpy(dtype=float)
    chosen_correct = (chosen_p >= 0.5) == y
    agent_cost = frame["direct_agent_cost"].to_numpy(dtype=float) + route * frame["routed_agent_cost"].to_numpy(dtype=float)
    total_cost = frame["direct_total_cost"].to_numpy(dtype=float) + route * frame["routed_total_cost"].to_numpy(dtype=float)
    return {
        "brier": float(np.mean((chosen_p - y) ** 2)),
        "accuracy": float(np.mean(chosen_correct)),
        "agent_cost": float(np.mean(agent_cost)),
        "total_cost": float(np.mean(total_cost)),
        "route_rate": float(np.mean(route)),
        "rescues": int(np.sum(route * frame["rescue"].to_numpy(dtype=int))),
        "harms": int(np.sum(route * frame["harm"].to_numpy(dtype=int))),
    }


def baseline_table(frame: pd.DataFrame, learned_score) -> pd.DataFrame:
    n = len(frame)
    learned = top_fraction_decision(frame, learned_score, 0.20)
    uncertainty = top_fraction_decision(frame, frame["direct_uncertainty"], 0.20)
    oracle = top_fraction_decision(frame, frame["brier_improvement"], 0.20)
    rng = np.random.default_rng(433)
    random_results = []
    for _ in range(500):
        randomized = np.zeros(n, dtype=int)
        blocks = frame.groupby(["model", "date_partition"], sort=False).indices
        for indices in blocks.values():
            indices = np.asarray(indices, dtype=int)
            route_count = int(learned[indices].sum())
            if route_count:
                selected = rng.choice(indices, size=route_count, replace=False)
                randomized[selected] = 1
        random_results.append(policy_metrics(frame, randomized))
    random_mean = {key: float(np.mean([row[key] for row in random_results])) for key in random_results[0]}
    rows = {
        "always_direct": policy_metrics(frame, np.zeros(n, dtype=int)),
        "always_route": policy_metrics(frame, np.ones(n, dtype=int)),
        "matched_random_mean": random_mean,
        "fixed_top20_uncertainty": policy_metrics(frame, uncertainty),
        "learned_top20": policy_metrics(frame, learned),
        "ex_post_oracle_top20": policy_metrics(frame, oracle),
    }
    return pd.DataFrame.from_dict(rows, orient="index")

