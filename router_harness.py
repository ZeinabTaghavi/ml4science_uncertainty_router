"""Shared experiment harness for the CS-433 uncertainty-aware router project.

Purpose
-------
Several people try different routing methods. To make the results comparable, everything
that is NOT the method is fixed here: data loading, the leakage guard, the cross-validation
folds, the routing rule, the metrics, the bootstrap and the results log. A teammate only
writes a *method* (see ``methods/template.py``) and calls :func:`cross_validate`.

Decision problem (recap)
------------------------
For every row (one question x one model) we either keep the cheap direct forecast
(``p_direct``) or pay for the expensive routed run (``p_routed``). A method gives every row a
**score; higher = route first**. The harness routes the top ``fraction`` (default 20 %) of
rows inside every ``model x date_partition`` block (count = ``max(1, ceil(fraction * n))``,
ties broken by ``row_id`` ascending: exactly the official ``top_fraction_decision``).
Quality is the mean Brier score of the chosen forecasts (lower is better), with the
semantics-normalised "primary" probabilities (columns ``p_direct``, ``p_routed``).

Method interface
----------------
A *method* is an object with two functions (subclass :class:`RouterMethod` or just duck-type):

* ``fit(frame) -> self``: ``frame`` is a training DataFrame **with** outcome columns, so you can
  build targets with :func:`target_delta` (regression on Brier improvement) or
  :func:`target_help` (classification: did routing help?).
* ``score(frame) -> 1-D np.ndarray``: ``frame`` contains only the columns that also exist in
  the hidden test file (ids + pre-routing features). The harness strips every outcome column
  before calling it, so a method *cannot* peek at ``y``, ``p_routed`` or ``brier_improvement``
  when scoring. Higher score = route first.

``method_factory`` is a zero-argument callable returning a fresh, unfitted method, e.g.
``lambda: RidgeDelta(alpha=10)``.

Rules that keep the comparison honest
-------------------------------------
1. Choose and tune methods with :func:`cross_validate` on the TRAIN set only
   (question-grouped folds; out-of-fold scores).
2. The validation set is for reporting: call :func:`final_run` once for the method you
   decided on. It refuses to run unless ``final=True`` and refuses a second final run for the
   same owner + name, or the same owner + (method source + parameters) hash. This is an
   HONOR-SYSTEM convention that only guards against accidents: renaming a method or editing
   its code gets around it. **Never choose methods by validation results.**
3. Every try, including bad ones, is logged with :func:`log_result` (file
   ``results/experiments.csv`` next to this module; rows are only ever appended).
4. Test outcomes do not exist in the data given to us. Nothing here touches the test file
   except reading its feature columns for the leakage guard.
5. Only :class:`FeatureBuilder` is guarded against leakage. If you read raw columns of the
   frame yourself, you are responsible for using pre-routing columns only (never ``y``,
   ``p_routed``, ``brier_*``...). ``score()`` cannot see outcome columns at all.

Project decisions (supervisor, 2026-11-28)
-----------------------------------------
* **Primary analysis = no market.** By default every method runs WITHOUT the three market columns
  (``MARKET_FEATURES``): ``cross_validate`` / ``final_run`` / ... remove them from the frames handed to
  ``fit()`` and ``score()``, and ``FEATURE_COLUMNS`` (the default feature list) excludes them. Market-based
  runs are a SECONDARY comparison: pass ``use_market=True`` explicitly (the flag is logged).
* **``is_augmented`` is never a predictor.** The augmentation negated selected FALSE questions into TRUE
  ones, so the flag reveals how outcomes were used to build the data. The leakage guard refuses it and the
  harness removes it from every frame a method sees.
* **Encoding.** The data-card ("primary") encoding is the main analysis; ``paper_encoding_view(frame)`` gives
  the ``_paper_encoding`` sensitivity check. ``p_direct`` / ``p_routed`` are already P(YES): never transform them.

Reference policies (not methods) every result is compared with: ``always_direct``,
``uncertainty_gate`` (route by ``direct_uncertainty``), ``random_matched`` (same number of
rows per block, chosen at random) and, as a SECONDARY reference only, ``market_gate`` (route by
``direct_market_disagreement`` = |p_direct - external_market_probability|; no fitting; uses the market).

Sign convention: every difference in this module is **method minus reference** in mean Brier,
so a NEGATIVE number means the method is better.

Secondary robustness checks: :func:`cross_validate_lopo` (leave one date_partition out),
:func:`cross_validate_forward` (train on earlier partitions, test on the next one) and
:func:`repeated_cv` (several fold seeds).

Only numpy, pandas and scikit-learn (inside methods) are required by the harness; matplotlib is used by the notebook.
"""

from __future__ import annotations

import csv
import difflib
import datetime as _dt
import hashlib
import importlib.util
import inspect
import json
import math
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "SEED", "PRIMARY_FRACTION", "BLOCK", "FEATURE_COLUMNS", "FEATURE_COLUMNS_WITH_MARKET", "MARKET_FEATURES",
    "EXCLUDED_FEATURES", "RouterMethod", "LeakageError", "method_columns", "paper_encoding_view",
    "FeatureBuilder", "load_data", "get_feature_columns", "check_feature_columns",
    "make_design_matrix", "make_folds", "target_delta", "target_help", "route_top_fraction",
    "evaluate_route", "baselines_table", "cross_validate", "cross_validate_lopo",
    "cross_validate_forward", "repeated_cv", "final_run", "log_result",
    "cluster_bootstrap_mean", "paired_diff_ci", "strip_outcomes", "fmt_ci", "DEFAULT_LOG",
]

SEED = 433                  # same seed as the official evaluator and notebook 01
PRIMARY_FRACTION = 0.2      # primary budget: top 20 % per model x date_partition block
BLOCK = ["model", "date_partition"]
LOGLOSS_CLIP = 0.01         # a-priori choice (not tuned), same as notebook 01
DEFAULT_LOG = Path(__file__).resolve().parent / "results" / "experiments.csv"   # independent of the cwd

# ----------------------------------------------------------------------------------------
# Column roles (from data/data_dictionary.csv; verified against the files in load_data).
# ----------------------------------------------------------------------------------------
IDENTIFIER_COLUMNS = ["row_id", "question_id", "split_group_id", "date_partition", "split"]
TEXT_COLUMNS = ["question", "direct_response_text"]            # pre-routing but free text
NUMERIC_FEATURES = [
    "question_word_count", "question_char_count",
    "external_market_probability", "external_market_uncertainty", "p_direct",
    "direct_uncertainty", "direct_market_disagreement", "yhat_direct", "parsable_direct",
    "direct_probability_semantics_override", "p_direct_paper_encoding",
    "direct_uncertainty_paper_encoding", "direct_encoding_disagreement",
    "direct_agent_cost", "direct_filter_cost", "direct_total_cost",
    "direct_completion_tokens", "direct_prompt_tokens", "direct_reasoning_tokens",
    "direct_tool_calls", "direct_llm_calls", "direct_response_word_count",
    "direct_response_char_count", "direct_response_url_count",
]
CATEGORICAL_FEATURES = ["model", "source"]
#: The external-market columns. Primary analysis: NOT used (supervisor decision); secondary comparison only.
MARKET_FEATURES = ["external_market_probability", "external_market_uncertainty", "direct_market_disagreement"]
#: Pre-routing columns that are in the test file but must never be used as predictors, with the reason.
EXCLUDED_FEATURES = {
    "is_augmented": "the augmentation negated selected FALSE questions into TRUE ones, so the flag reveals how the "
                    "outcomes were used to build the data (is_augmented == 1 implies y == 1); excluded by project decision",
}
#: Every allowed pre-routing feature, market included (for the SECONDARY, market-based comparison).
FEATURE_COLUMNS_WITH_MARKET = NUMERIC_FEATURES + CATEGORICAL_FEATURES
#: Default feature list (PRIMARY analysis): every allowed pre-routing feature except the market columns.
FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS_WITH_MARKET if c not in MARKET_FEATURES]
#: Columns of the hidden test file.
TEST_COLUMNS = IDENTIFIER_COLUMNS + TEXT_COLUMNS + list(EXCLUDED_FEATURES) + FEATURE_COLUMNS_WITH_MARKET


def method_columns(use_market: bool = False) -> list[str]:
    """Columns a method may see in ``score()``: the test-file columns minus ``EXCLUDED_FEATURES`` and, unless
    ``use_market``, minus ``MARKET_FEATURES``. ``fit()`` sees the same columns plus the outcome columns."""
    drop = set(EXCLUDED_FEATURES) | (set() if use_market else set(MARKET_FEATURES))
    return [c for c in TEST_COLUMNS if c not in drop]


class LeakageError(ValueError):
    """Raised when a feature column could carry information that is unavailable before routing."""


class RouterMethod(ABC):
    """Interface of a routing method (duck typing is fine too).

    ``fit`` gets a training frame with outcomes; ``score`` gets an outcome-free frame and must
    return one float per row (higher = route first). Optional attribute ``n_features_`` is
    logged if present.
    """

    name: str = "unnamed_method"

    @abstractmethod
    def fit(self, frame: pd.DataFrame) -> "RouterMethod":
        ...

    @abstractmethod
    def score(self, frame: pd.DataFrame) -> np.ndarray:
        ...


# ----------------------------------------------------------------------------------------
# Data loading and leakage guard
# ----------------------------------------------------------------------------------------
def load_data(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(train, validation, test)``.

    ``train`` / ``validation`` have all 71 columns, including the primary-encoding target
    ``brier_improvement`` (alias column ``delta`` is added: same values), ``p_direct``, ``y``,
    ``rescue``, ``harm``. ``test`` has only the 34 id + pre-routing columns (no outcomes).
    ``data_dir`` may be relative to the repo root (searched upwards from the working directory)
    or absolute.
    """
    path = Path(data_dir)
    if not (path / "routing_train.csv").exists():
        for base in [Path.cwd(), *Path.cwd().resolve().parents, Path(__file__).resolve().parent]:
            if (base / data_dir / "routing_train.csv").exists():
                path = base / data_dir
                break
        else:
            raise FileNotFoundError(f"Could not find {data_dir}/routing_train.csv")
    train = pd.read_csv(path / "routing_train.csv")
    validation = pd.read_csv(path / "routing_validation.csv")
    test = pd.read_csv(path / "routing_test_features.csv")
    assert set(test.columns) == set(TEST_COLUMNS), "test columns differ from the harness' column roles"
    assert test.columns.tolist() == [c for c in train.columns if c in test.columns], "column order changed"
    assert "y" not in test.columns and "brier_improvement" not in test.columns
    for frame in (train, validation):
        frame["delta"] = frame["brier_improvement"]
    return train, validation, test


def check_feature_columns(feature_cols: Iterable[str], test: pd.DataFrame | None = None) -> list[str]:
    """Hard leakage guard. Returns ``list(feature_cols)`` or raises :class:`LeakageError`.

    Allowed: numeric / categorical pre-routing columns (``FEATURE_COLUMNS_WITH_MARKET``; the market
    columns are allowed by the guard, but only runs with ``use_market=True`` can see them). Refused, with a
    reason: ``EXCLUDED_FEATURES`` (``is_augmented``), outcome / routed-run / target columns (``y``, ``p_routed``, ``yhat_routed``,
    ``brier_*``, ``delta``, ``rescue``, ``harm``, ``routed_*``...), identifiers (``row_id``,
    ``date_partition``... they identify rows, they are not features), free text, and unknown
    columns. If ``test`` is given, every column must also exist in the test file.
    """
    cols = list(feature_cols)
    problems = []
    for c in cols:
        if c in FEATURE_COLUMNS_WITH_MARKET:
            continue
        low = c.lower()
        if c in EXCLUDED_FEATURES:
            problems.append(f"'{c}' is excluded: {EXCLUDED_FEATURES[c]}")
        elif c in IDENTIFIER_COLUMNS:
            problems.append(f"'{c}' is an identifier, not a feature")
        elif c in TEXT_COLUMNS:
            problems.append(f"'{c}' is free text; encode it yourself before use")
        elif c == "y" or c == "delta" or "routed" in low or low.startswith("brier") or c in (
                "rescue", "harm", "accuracy_improvement") or low.startswith("route") or "incremental" in low \
                or low.startswith("sequential"):
            problems.append(f"'{c}' is an outcome / routed-run / target column and is NOT available before routing")
        else:
            near = difflib.get_close_matches(c, FEATURE_COLUMNS_WITH_MARKET, n=1)
            hint = f" (did you mean '{near[0]}'?)" if near else ""
            problems.append(f"'{c}' is not a known pre-routing feature{hint}")
    if test is not None:
        problems += [f"'{c}' is missing from the test file" for c in cols if c not in test.columns]
    if len(set(cols)) != len(cols):
        problems.append("duplicate column names")
    if problems:
        raise LeakageError("Leakage guard: " + "; ".join(problems))
    return cols


def get_feature_columns(train: pd.DataFrame, test: pd.DataFrame, use_market: bool = False) -> list[str]:
    """Default features: ``FEATURE_COLUMNS`` (no market; ``use_market=True``: ``FEATURE_COLUMNS_WITH_MARKET``)
    that exist in BOTH train and test, after the guard."""
    base = FEATURE_COLUMNS_WITH_MARKET if use_market else FEATURE_COLUMNS
    cols = [c for c in base if c in train.columns and c in test.columns]
    return check_feature_columns(cols, test)


class FeatureBuilder:
    """Turn raw feature columns into a numeric matrix, fitting every statistic on TRAIN only.

    * numeric columns: median imputation, then (if ``standardize``) z-scoring with the TRAIN
      mean / std; standardised values are clipped to ``+-clip`` (default 5, fit-time parameter;
      ``clip=None`` disables) so one extreme row cannot dominate; columns that are constant
      in the fitting frame are dropped;
    * categorical columns (``model``, ``source``): one-hot over the levels seen in training;
      unseen levels become all zeros.

    Usage::

        fb = FeatureBuilder(feature_cols).fit(train_frame)
        X_train = fb.transform(train_frame); X_new = fb.transform(other_frame)
        fb.feature_names_, fb.n_features_
    """

    def __init__(self, feature_cols: Sequence[str] | None = None, standardize: bool = True,
                 clip: float | None = 5.0):
        self.feature_cols = check_feature_columns(FEATURE_COLUMNS if feature_cols is None else feature_cols)
        self.standardize = standardize
        self.clip = clip

    def fit(self, frame: pd.DataFrame) -> "FeatureBuilder":
        self.num_cols_ = [c for c in self.feature_cols if c in NUMERIC_FEATURES]
        self.cat_cols_ = [c for c in self.feature_cols if c in CATEGORICAL_FEATURES]
        num = frame[self.num_cols_].astype(float)
        self.median_ = num.median().fillna(0.0)
        filled = num.fillna(self.median_)
        mean, std = filled.mean(), filled.std(ddof=0)
        self.keep_ = [c for c in self.num_cols_ if std[c] > 1e-12]
        self.mean_ = mean[self.keep_] if self.standardize else mean[self.keep_] * 0.0
        self.scale_ = std[self.keep_] if self.standardize else std[self.keep_] * 0.0 + 1.0
        self.levels_ = {c: sorted(frame[c].dropna().astype(str).unique()) for c in self.cat_cols_}
        self.feature_names_ = list(self.keep_) + [f"{c}={lv}" for c in self.cat_cols_ for lv in self.levels_[c]]
        self.n_features_ = len(self.feature_names_)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.keep_:
            x = frame[self.keep_].astype(float).fillna(self.median_[self.keep_])
            z = ((x - self.mean_) / self.scale_).to_numpy()
            if self.standardize and self.clip is not None:
                z = np.clip(z, -self.clip, self.clip)
            parts.append(z)
        for c in self.cat_cols_:
            values = frame[c].astype(str).to_numpy()
            parts.append(np.stack([(values == lv).astype(float) for lv in self.levels_[c]], axis=1))
        return np.hstack(parts) if parts else np.zeros((len(frame), 0))

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)


def make_design_matrix(frame: pd.DataFrame, feature_cols: Sequence[str] | None = None,
                       builder: FeatureBuilder | None = None) -> tuple[np.ndarray, FeatureBuilder]:
    """Convenience wrapper: ``(X, builder)``.

    With ``builder=None`` a new :class:`FeatureBuilder` is **fitted on ``frame``**, so only pass
    training rows then. Pass the returned builder back in to transform validation/other rows
    with the training statistics.
    """
    if builder is None:
        builder = FeatureBuilder(feature_cols).fit(frame)
    return builder.transform(frame), builder


def strip_outcomes(frame: pd.DataFrame, use_market: bool = False) -> pd.DataFrame:
    """Keep only the columns ``score`` may see: :func:`method_columns` (test-file columns without
    ``is_augmented`` and, unless ``use_market``, without the market columns)."""
    keep = set(method_columns(use_market))
    return frame[[c for c in frame.columns if c in keep]].copy()


def _fit_view(frame: pd.DataFrame, use_market: bool) -> pd.DataFrame:
    """What ``fit()`` may see: everything except ``EXCLUDED_FEATURES`` and (unless ``use_market``) the market columns."""
    drop = set(EXCLUDED_FEATURES) | (set() if use_market else set(MARKET_FEATURES))
    return frame[[c for c in frame.columns if c not in drop]].copy()


_PAPER_SWAP = {"p_direct": "p_direct_paper_encoding", "direct_uncertainty": "direct_uncertainty_paper_encoding",
               "p_routed": "p_routed_paper_encoding", "brier_direct": "brier_direct_paper_encoding",
               "brier_routed": "brier_routed_paper_encoding", "brier_improvement": "brier_improvement_paper_encoding",
               "route_improves_brier": "route_improves_brier_paper_encoding"}


def paper_encoding_view(frame: pd.DataFrame) -> pd.DataFrame:
    """SENSITIVITY CHECK: a copy of ``frame`` in which the primary-encoding columns are replaced by their
    ``_paper_encoding`` versions (``p_direct``, ``direct_uncertainty``, ``p_routed``, ``brier_*``, ``delta``;
    ``direct_market_disagreement`` is recomputed from the new ``p_direct``). Everything else is unchanged, so
    the result can be passed to :func:`cross_validate`, :func:`baselines_table`, ... exactly like the original.
    Works for train / validation and for the outcome-free test frame. ``frame.attrs['encoding'] = 'paper'``.
    """
    out = frame.copy()
    for col, paper in _PAPER_SWAP.items():
        if col in out.columns:
            out[col] = out[paper]
    if "delta" in out.columns:
        out["delta"] = out["brier_improvement"]
    if "direct_market_disagreement" in out.columns:
        out["direct_market_disagreement"] = (out["p_direct"] - out["external_market_probability"]).abs()
    out.attrs["encoding"] = "paper"
    return out


def _encoding(frame: pd.DataFrame) -> str:
    return frame.attrs.get("encoding", "primary")


def target_delta(frame: pd.DataFrame) -> np.ndarray:
    """Regression target: Brier improvement Delta = Brier_direct - Brier_routed (primary encoding)."""
    return frame["brier_improvement"].to_numpy(dtype=float)


def target_help(frame: pd.DataFrame) -> np.ndarray:
    """Classification target: 1 if routing strictly improved the Brier score (Delta > 0), else 0."""
    return (frame["brier_improvement"].to_numpy(dtype=float) > 0).astype(int)


# ----------------------------------------------------------------------------------------
# Folds
# ----------------------------------------------------------------------------------------
def make_folds(train: pd.DataFrame, n_splits: int = 5, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Question-grouped, date_partition-balanced folds: list of ``(train_idx, valid_idx)``.

    Indices are **positional** (use ``frame.iloc``). No ``split_group_id`` (= question) appears
    in two folds. Within every ``date_partition`` the questions are shuffled with ``seed`` and
    each one is given to the fold currently holding the fewest rows of that partition (ties:
    fewest rows overall, then lowest fold number), so every fold sees every time period.
    Deterministic for a given ``seed``.
    """
    rng = np.random.default_rng(seed)
    groups = (train.assign(_pos=np.arange(len(train)))
              .groupby(["date_partition", "split_group_id"], sort=True)["_pos"].apply(np.array))
    fold_of = {}
    total = np.zeros(n_splits, dtype=int)
    for part in sorted(groups.index.get_level_values(0).unique()):
        qs = list(groups.loc[part].index)
        order = rng.permutation(len(qs))
        in_part = np.zeros(n_splits, dtype=int)
        for qi in order:
            q = qs[qi]
            f = min(range(n_splits), key=lambda k: (in_part[k], total[k], k))
            fold_of[q] = f
            size = len(groups.loc[(part, q)])
            in_part[f] += size
            total[f] += size
    fold = train["split_group_id"].map(fold_of).to_numpy()
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_splits)]


# ----------------------------------------------------------------------------------------
# Routing rule and metrics
# ----------------------------------------------------------------------------------------
def route_top_fraction(frame: pd.DataFrame, score, fraction: float = PRIMARY_FRACTION) -> np.ndarray:
    """0/1 routing vector: top ``fraction`` of ``score`` inside each model x date_partition block.

    Identical to the official ``top_fraction_decision`` (count = max(1, ceil(fraction * n)),
    ties by ``row_id`` ascending); the only addition is that ``fraction <= 0`` routes nothing.
    """
    score = np.asarray(score, dtype=float)
    if score.shape != (len(frame),):
        raise ValueError(f"score must be 1-D with one value per row ({len(frame)}), got shape {score.shape}")
    if not np.all(np.isfinite(score)):
        raise ValueError("score contains NaN or infinite values")
    if fraction > 1:
        raise ValueError("fraction must be <= 1")
    route = np.zeros(len(frame), dtype=int)
    if fraction <= 0:
        return route
    row_id = frame["row_id"].to_numpy()
    for idx in frame.groupby(BLOCK, sort=False).indices.values():
        idx = np.asarray(idx)
        order = np.lexsort((row_id[idx], -score[idx]))
        k = max(1, int(math.ceil(fraction * len(idx))))
        route[idx[order[:k]]] = 1
    return route


def _random_probability(frame: pd.DataFrame, reference_route) -> np.ndarray:
    """Per-row routing probability of a random policy routing as many rows per block as ``reference_route``."""
    ref = np.asarray(reference_route)
    prob = np.zeros(len(frame))
    for idx in frame.groupby(BLOCK, sort=False).indices.values():
        prob[idx] = ref[idx].sum() / len(idx)
    return prob


def _row_brier(frame: pd.DataFrame, route) -> np.ndarray:
    r = np.asarray(route, dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    return (1 - r) * (frame["p_direct"].to_numpy() - y) ** 2 + r * (frame["p_routed"].to_numpy() - y) ** 2


def evaluate_route(frame: pd.DataFrame, route) -> dict:
    """Metrics of a routing vector (primary encoding).

    ``route`` is 0/1 or a probability in [0, 1] per row (then every number is the exact
    expectation over the random decision). Returns ``brier`` (lower = better), ``log_loss``
    (probabilities clipped to [0.01, 0.99]), ``accuracy`` (p >= 0.5), ``agent_cost`` (USD per
    row: direct run on every row + routed run on routed rows), ``total_cost``, ``route_rate``,
    ``n_routed``, ``rescues``, ``harms`` (label-based, as in the official evaluator).
    """
    r = np.asarray(route, dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    p_d, p_r = frame["p_direct"].to_numpy(dtype=float), frame["p_routed"].to_numpy(dtype=float)

    def logloss(p):
        p = np.clip(p, LOGLOSS_CLIP, 1 - LOGLOSS_CLIP)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    agent = frame["direct_agent_cost"].to_numpy() + r * frame["routed_agent_cost"].to_numpy()
    total = frame["direct_total_cost"].to_numpy() + r * frame["routed_total_cost"].to_numpy()
    return {
        "brier": float(_row_brier(frame, r).mean()),
        "log_loss": float(((1 - r) * logloss(p_d) + r * logloss(p_r)).mean()),
        "accuracy": float(((1 - r) * ((p_d >= 0.5) == y) + r * ((p_r >= 0.5) == y)).mean()),
        "agent_cost": float(agent.mean()),
        "total_cost": float(total.mean()),
        "route_rate": float(r.mean()),
        "n_routed": float(r.sum()),
        "rescues": float((r * frame["rescue"].to_numpy()).sum()),
        "harms": float((r * frame["harm"].to_numpy()).sum()),
    }


def baselines_table(frame: pd.DataFrame, fraction: float = PRIMARY_FRACTION,
                    include_oracle: bool = False) -> pd.DataFrame:
    """Reference policies, as in notebook 01 (primary encoding, same block-wise budget).

    Rows: ``always_direct``, ``always_route``, ``random_matched_top20`` (exact expectation of
    routing the same number of rows per block at random), ``uncertainty_top20`` (route by
    ``direct_uncertainty``), ``market_disagreement_top20`` (SECONDARY reference: route by
    ``direct_market_disagreement`` = |p_direct - external_market_probability|; a no-fit
    reference policy that uses the market, NOT a method). ``include_oracle=True`` adds ``oracle_top20 (UNATTAINABLE)``, which
    uses the true Delta and is only a ceiling.
    """
    n = len(frame)
    gate = route_top_fraction(frame, frame["direct_uncertainty"], fraction)
    routes = {
        "always_direct": np.zeros(n, dtype=int),
        "always_route": np.ones(n, dtype=int),
        "random_matched_top20": _random_probability(frame, gate),
        "uncertainty_top20": gate,
        "market_disagreement_top20": route_top_fraction(frame, frame["direct_market_disagreement"], fraction),
    }
    if include_oracle:
        routes["oracle_top20 (UNATTAINABLE)"] = route_top_fraction(frame, frame["brier_improvement"], fraction)
    return pd.DataFrame({k: evaluate_route(frame, v) for k, v in routes.items()}).T


# ----------------------------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------------------------
def cluster_bootstrap_mean(values, groups, n_boot: int = 1000, seed: int = SEED):
    """Mean of ``values`` with a 95 % percentile CI from resampling clusters (questions).

    Returns ``(point, low, high, replicates)``; same estimator as notebook 01.
    """
    values = np.asarray(values, dtype=float)
    codes, uniques = pd.factorize(np.asarray(groups))
    g = len(uniques)
    sums = np.bincount(codes, weights=values, minlength=g)
    counts = np.bincount(codes, minlength=g).astype(float)
    weights = np.random.default_rng(seed).multinomial(g, np.full(g, 1.0 / g), size=n_boot)
    reps = (weights @ sums) / (weights @ counts)
    return float(values.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)), reps


def paired_diff_ci(loss_a, loss_b, groups, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float, float]:
    """Question-clustered bootstrap CI of mean(loss_a - loss_b). Negative = A better (lower loss).

    Same ``seed`` -> same resamples for every comparison, so differences are paired.
    """
    m, lo, hi, _ = cluster_bootstrap_mean(np.asarray(loss_a) - np.asarray(loss_b), groups, n_boot, seed)
    return m, lo, hi


def fmt_ci(point: float, lo: float, hi: float, digits: int = 4) -> str:
    """``+0.0072 [-0.0101, +0.0273]``."""
    return f"{point:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


# ----------------------------------------------------------------------------------------
# Safety checks around user code (clear messages for the usual mistakes)
# ----------------------------------------------------------------------------------------
def _require_split(frame: pd.DataFrame, expected: str, who: str) -> None:
    """Reject swapped or concatenated frames: ``frame['split']`` must be ``expected`` on every row."""
    if "split" not in frame.columns:
        raise ValueError(f"{who}: the frame has no 'split' column; pass the frame returned by load_data().")
    found = sorted(map(str, frame["split"].unique()))
    if found != [expected]:
        raise ValueError(f"{who}: expected the {expected.upper()} frame (split == '{expected}') but the "
                         f"frame contains split values {found}. Did you pass the wrong frame, or "
                         f"train + validation concatenated? Use `train, validation, test = load_data()`.")


def _check_folds(train: pd.DataFrame, folds, require_cover: bool = True) -> None:
    """Folds must be question-disjoint (train part vs held-out part) and, if required, cover every row once."""
    q = train["split_group_id"].to_numpy()
    seen = np.zeros(len(train), dtype=int)
    for k, (tr, va) in enumerate(folds):
        tr, va = np.asarray(tr), np.asarray(va)
        if set(tr) & set(va):
            raise ValueError(f"fold {k}: a row is in both the fit part and the held-out part")
        shared = set(q[tr]) & set(q[va])
        if shared:
            raise ValueError(f"fold {k}: {len(shared)} question(s) appear in both fit and held-out parts "
                             f"(e.g. {sorted(shared)[:3]}); folds must be grouped by split_group_id")
        seen[va] += 1
    if (seen > 1).any():
        raise ValueError("a row is held out in more than one fold")
    if require_cover and (seen == 0).any():
        raise ValueError(f"folds do not cover the train set ({int((seen == 0).sum())} rows never held out)")


def _new_method(factory, created: list):
    """Call the factory, with friendly errors for an instance instead of a factory or a shared instance."""
    if not isinstance(factory, type) and hasattr(factory, "fit") and hasattr(factory, "score"):
        raise TypeError("pass a FACTORY (a function returning a new method), e.g. `lambda: MyMethod()`, "
                        "not a method instance: every fold needs a fresh, unfitted method.")
    if not callable(factory):
        raise TypeError("method_factory must be callable, e.g. `lambda: MyMethod()`.")
    method = factory()
    if any(method is old for old in created):
        raise RuntimeError("the factory returned the SAME object twice. It must build a new method every call "
                           "(`lambda: MyMethod()`, not `lambda: my_instance`), otherwise folds leak into each other.")
    if not (hasattr(method, "fit") and hasattr(method, "score")):
        raise TypeError(f"the factory returned {type(method).__name__}, which has no fit() and score() methods.")
    created.append(method)
    return method


def _fit_method(method, frame: pd.DataFrame, where: str, use_market: bool = False):
    try:
        fitted = method.fit(_fit_view(frame, use_market))   # a copy: a method cannot change the harness' frame
    except KeyError as err:
        if str(err).strip("'\"") in MARKET_FEATURES or str(err).strip("'\"") in EXCLUDED_FEATURES:
            raise RuntimeError(f"{where}: fit() asked for column {err}, which is removed. The primary analysis runs "
                               f"without the market columns (pass use_market=True for the secondary comparison), "
                               f"and is_augmented is never available.") from err
        raise
    if fitted is None:
        raise RuntimeError(f"{where}: fit() returned None. End fit() with `return self`.")
    return fitted


def _score_method(method, frame: pd.DataFrame, where: str, use_market: bool = False) -> np.ndarray:
    """Score the outcome-free frame, validate the output, and run two guard checks:

    * a constant score is legal but useless (all ties are broken by ``row_id``): it raises a warning;
    * a score that depends on the other rows being scored (``.rank()``, re-standardising, ...) breaks the
      rule "score() is stateless" and makes CV scores incomparable with the final run: it raises ``ValueError``.
      The check re-scores the first rows alone and compares.
    """
    stripped = strip_outcomes(frame, use_market)
    arr = _score_core(method, stripped, where)
    if np.ptp(arr) == 0:
        warnings.warn(f"{where}: score() is constant, so every row ties and the routing decision is decided "
                      f"by row_id only. Is the model collapsed (e.g. all-zero predictions)?", stacklevel=3)
    k = min(20, len(stripped) // 2)
    if k >= 5:
        part = _score_core(method, stripped.iloc[:k], where + " (stateless check)")
        if not np.allclose(part, arr[:k], rtol=1e-7, atol=1e-9):
            raise ValueError(f"{where}: score() depends on the other rows being scored (scoring the first {k} rows "
                             f"alone gives different numbers than scoring them together with the rest). "
                             f"score() must be stateless: compute every statistic (scale, median, rank, threshold) "
                             f"in fit(), not from the frame passed to score().")
    return arr


def _score_core(method, stripped: pd.DataFrame, where: str) -> np.ndarray:
    """Call ``score`` on an already outcome-free frame and validate what comes back."""
    try:
        raw = method.score(stripped)
    except KeyError as err:
        hint = (" It is a market column: the primary analysis runs without the market; pass use_market=True "
                "for the secondary, market-based comparison." if str(err).strip("'\"") in MARKET_FEATURES else "")
        raise RuntimeError(f"{where}: score() asked for column {err}, which it cannot see. score() only sees "
                           f"the test-file columns (ids + pre-routing features, without is_augmented and, by "
                           f"default, without the market columns); outcomes such as y, p_routed or "
                           f"brier_improvement are removed. Learn from them in fit(), not in score().{hint}") from err
    n = len(stripped)
    if isinstance(raw, pd.DataFrame):
        raise RuntimeError(f"{where}: score() returned a DataFrame; return a 1-D array (one number per row).")
    if isinstance(raw, pd.Series) and not raw.index.equals(stripped.index):
        try:
            raw = raw.reindex(stripped.index)
        except Exception as err:   # duplicate labels etc.
            raise RuntimeError(f"{where}: score() returned a Series whose index cannot be aligned with the "
                               f"frame ({err}). Return `.to_numpy()` in row order.") from err
        if raw.isna().any():
            raise RuntimeError(f"{where}: score() returned a Series whose index does not match the frame's rows. "
                               f"Return `.to_numpy()` in row order.")
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as err:
        raise RuntimeError(f"{where}: score() must return numbers ({err}).") from err
    if arr.ndim == 2 and arr.shape == (n, 2):
        raise RuntimeError(f"{where}: score() returned an (n, 2) array. If this is predict_proba, return the "
                           f"probability of the positive class: predict_proba(X)[:, 1].")
    if arr.ndim != 1:
        raise RuntimeError(f"{where}: score() must return a 1-D array, got shape {arr.shape}.")
    if len(arr) != n:
        raise RuntimeError(f"{where}: score() returned {len(arr)} values for {n} rows.")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{where}: score() returned {int((~np.isfinite(arr)).sum())} NaN/infinite value(s).")
    return arr


def _config_hash(method) -> str:
    """Hash of a method's class source + constructor-set parameters (taken from an UNFITTED instance)."""
    try:
        source = inspect.getsource(type(method))
    except (OSError, TypeError):
        source = type(method).__qualname__
    params = {k: repr(v) for k, v in sorted(vars(method).items())}
    return hashlib.sha1((source + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:12]


def _code_hash() -> str:
    return hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]


# ----------------------------------------------------------------------------------------
# Comparison against the reference policies
# ----------------------------------------------------------------------------------------
def _compare(frame: pd.DataFrame, route: np.ndarray, fraction: float, n_boot: int, seed: int) -> dict:
    n = len(frame)
    gate = route_top_fraction(frame, frame["direct_uncertainty"], fraction)
    market = route_top_fraction(frame, frame["direct_market_disagreement"], fraction)
    rand = _random_probability(frame, route)
    refs = {"always_direct": np.zeros(n, dtype=int), "uncertainty_gate": gate, "random_matched": rand,
            "market_gate": market}
    metrics = {"method": evaluate_route(frame, route), **{k: evaluate_route(frame, v) for k, v in refs.items()}}
    mine = _row_brier(frame, route)
    groups = frame["split_group_id"].to_numpy()
    diffs = {f"vs_{k}": paired_diff_ci(mine, _row_brier(frame, v), groups, n_boot, seed) for k, v in refs.items()}
    return {"metrics": metrics, "diffs": diffs}


def _word(ci: tuple) -> str:
    return "better (CI below 0)" if ci[2] < 0 else "worse (CI above 0)" if ci[1] > 0 else "indistinguishable (CI includes 0)"


def _summary(comp: dict, fraction: float, n_features: float, extra: dict) -> dict:
    s = {"fraction": fraction, "brier": comp["metrics"]["method"]["brier"],
         "route_rate": comp["metrics"]["method"]["route_rate"], "agent_cost": comp["metrics"]["method"]["agent_cost"],
         "n_features": n_features}
    for key, (m, lo, hi) in comp["diffs"].items():
        s[key], s[key + "_lo"], s[key + "_hi"] = m, lo, hi
    d = comp["diffs"]
    s["verdict"] = (f"vs always_direct: {_word(d['vs_always_direct'])}; vs uncertainty_gate: "
                    f"{_word(d['vs_uncertainty_gate'])}; (secondary) vs market_gate: {_word(d['vs_market_gate'])}")
    s.update(extra)
    return s


def _run_folds(method_factory, frame: pd.DataFrame, folds, label: str = "fold", use_market: bool = False):
    """Fit a fresh method per fold on the fold's fit part only; return (oof scores, n_features list, config hash)."""
    oof = np.full(len(frame), np.nan)
    created: list = []
    probe = _new_method(method_factory, created)            # unfitted instance
    chash = _config_hash(probe) + ("+market" if use_market else "")   # hashed BEFORE fitting (constructor parameters only)
    n_features = []
    for k, (tr_idx, va_idx) in enumerate(folds):
        where = f"{label} {k}"
        method = probe if k == 0 else _new_method(method_factory, created)
        method = _fit_method(method, frame.iloc[tr_idx], where, use_market)
        oof[va_idx] = _score_method(method, frame.iloc[va_idx], where, use_market)
        n_features.append(float(getattr(method, "n_features_", float("nan"))))
    return oof, n_features, chash


def _oof_result(frame, oof, fraction, n_boot, n_features, chash, extra) -> dict:
    route = route_top_fraction(frame, oof, fraction)
    comp = _compare(frame, route, fraction, n_boot, SEED)
    nf = float(np.nanmax(n_features)) if len(n_features) and not np.all(np.isnan(n_features)) else float("nan")
    summary = _summary(comp, fraction, nf, {"config_hash": chash, "n_boot": n_boot, **extra})
    return {"oof_scores": oof, "route": route, **comp, "n_features_per_fold": n_features, "summary": summary}


def cross_validate(method_factory: Callable[[], RouterMethod], train: pd.DataFrame, folds=None,
                   fraction: float = PRIMARY_FRACTION, n_boot: int = 1000, fold_seed: int = SEED,
                   use_market: bool = False) -> dict:
    """Out-of-fold evaluation of a method on the TRAIN set.

    For each fold a fresh method is fitted on a COPY of the other folds and scores the held-out
    fold (outcome columns stripped). The out-of-fold scores of all rows are then turned into ONE
    routing decision with the block rule on the full train set, which is compared with the
    reference policies. Caveat: scores of different folds come from different fitted models,
    so rank-within-block mixes models; this is the standard OOF approximation.

    ``use_market=False`` (default, PRIMARY analysis): the method never sees the market columns.
    ``use_market=True``: SECONDARY, market-based comparison. ``summary`` records ``use_market`` and
    ``encoding`` (``"paper"`` if ``train`` came from :func:`paper_encoding_view`).

    Raises ``ValueError`` if ``train`` is not the train split, or if ``folds`` are not
    question-disjoint and covering. ``score()`` may return an array or an index-aligned Series;
    shape/NaN problems raise errors that name the fold.

    Returns a dict with
      ``oof_scores``  np.ndarray aligned with ``train`` rows;
      ``route``       0/1 routing vector from the OOF scores;
      ``metrics``     {"method", "always_direct", "uncertainty_gate", "random_matched", "market_gate"}
                      -> :func:`evaluate_route` dicts;
      ``diffs``       {"vs_always_direct", "vs_uncertainty_gate", "vs_random_matched", "vs_market_gate"}
                      -> ``(mean, lo, hi)`` of mean Brier (METHOD MINUS REFERENCE), question-clustered 95 % CI;
                      negative = method better;
      ``summary``     flat dict ready for :func:`log_result`; ``folds`` the folds used;
      ``n_features_per_fold`` (``summary['n_features']`` is the largest fold fit, i.e. levels seen in any fold).
    """
    _require_split(train, "train", "cross_validate")
    custom = folds is not None
    if folds is None:
        folds = make_folds(train, seed=fold_seed)
    _check_folds(train, folds, require_cover=True)
    oof, n_features, chash = _run_folds(method_factory, train, folds, use_market=use_market)
    res = _oof_result(train, oof, fraction, n_boot, n_features, chash,
                      {"n_folds": len(folds), "fold_seed": "custom" if custom else fold_seed,
                       "use_market": use_market, "encoding": _encoding(train)})
    res["folds"] = folds
    return res


def cross_validate_lopo(method_factory: Callable[[], RouterMethod], train: pd.DataFrame,
                        fraction: float = PRIMARY_FRACTION, n_boot: int = 1000, use_market: bool = False) -> dict:
    """Leave-one-date_partition-out CV on train: hold out each time period in turn.

    A harsher, time-aware robustness check than random grouped folds (the fit part contains later
    periods too, so it is not a forecast of the future). Same return structure as
    :func:`cross_validate`; ``summary['fold_seed']`` is ``"lopo"``.
    """
    _require_split(train, "train", "cross_validate_lopo")
    parts = train["date_partition"].to_numpy()
    folds = [(np.where(parts != p)[0], np.where(parts == p)[0]) for p in sorted(set(parts))]
    _check_folds(train, folds, require_cover=True)
    oof, n_features, chash = _run_folds(method_factory, train, folds, label="held-out partition", use_market=use_market)
    res = _oof_result(train, oof, fraction, n_boot, n_features, chash, {"n_folds": len(folds), "fold_seed": "lopo",
                      "use_market": use_market, "encoding": _encoding(train)})
    res["folds"] = folds
    return res


def cross_validate_forward(method_factory: Callable[[], RouterMethod], train: pd.DataFrame,
                           fraction: float = PRIMARY_FRACTION, n_boot: int = 1000,
                           first_test_partition: int = 4, use_market: bool = False) -> dict:
    """Forward-chaining CV on train: for the k-th date_partition (k >= ``first_test_partition``, 1-based)
    fit on all EARLIER partitions and score partition k. Closest to the real train -> validation -> test
    situation. Only the rows of the scored partitions are evaluated (baselines are computed on the
    same rows), so the numbers are not comparable with the all-rows CV; ``res['rows']`` gives their
    positions and ``res['evaluated_partitions']`` the partitions. ``summary['fold_seed']`` is ``"forward"``.
    """
    _require_split(train, "train", "cross_validate_forward")
    parts = np.asarray(sorted(set(train["date_partition"])))
    if len(parts) < first_test_partition:
        raise ValueError("not enough date partitions for forward chaining")
    col = train["date_partition"].to_numpy()
    folds = [(np.where(col < p)[0], np.where(col == p)[0]) for p in parts[first_test_partition - 1:]]
    _check_folds(train, folds, require_cover=False)
    oof, n_features, chash = _run_folds(method_factory, train, folds, label="forward partition", use_market=use_market)
    rows = np.where(np.isfinite(oof))[0]
    sub = train.iloc[rows]
    res = _oof_result(sub, oof[rows], fraction, n_boot, n_features, chash,
                      {"n_folds": len(folds), "fold_seed": "forward", "use_market": use_market,
                       "encoding": _encoding(train)})
    res.update(rows=rows, evaluated_partitions=list(parts[first_test_partition - 1:]), folds=folds)
    return res


def repeated_cv(method_factory: Callable[[], RouterMethod], train: pd.DataFrame, seeds=range(5),
                fraction: float = PRIMARY_FRACTION, n_boot: int = 200, n_splits: int = 5,
                use_market: bool = False) -> dict:
    """Repeat :func:`cross_validate` with several fold seeds to see how much the result depends on the split.

    Returns ``{"per_seed": DataFrame(seed, brier, vs_always_direct, vs_uncertainty_gate, ...),
    "brier_mean", "brier_sd", "vs_gate_mean", "vs_gate_sd", "vs_direct_mean", "vs_direct_sd",
    "vs_market_mean", "vs_market_sd", "n_boot"}``
    (differences are method minus reference, negative = method better; the sd is variability over FOLD SEEDS,
    not sampling variability; ``n_boot`` is only used for the per-seed CIs and is small by default for speed).
    """
    rows = []
    for seed in seeds:
        r = cross_validate(method_factory, train, folds=make_folds(train, n_splits, seed), fraction=fraction,
                           n_boot=n_boot, fold_seed=seed, use_market=use_market)
        rows.append({"seed": seed, "brier": r["summary"]["brier"], "vs_always_direct": r["diffs"]["vs_always_direct"][0],
                     "vs_uncertainty_gate": r["diffs"]["vs_uncertainty_gate"][0],
                     "vs_random_matched": r["diffs"]["vs_random_matched"][0],
                     "vs_market_gate": r["diffs"]["vs_market_gate"][0]})
    df = pd.DataFrame(rows)
    return {"per_seed": df, "brier_mean": float(df["brier"].mean()), "brier_sd": float(df["brier"].std(ddof=1)),
            "vs_gate_mean": float(df["vs_uncertainty_gate"].mean()), "vs_gate_sd": float(df["vs_uncertainty_gate"].std(ddof=1)),
            "vs_direct_mean": float(df["vs_always_direct"].mean()), "vs_direct_sd": float(df["vs_always_direct"].std(ddof=1)),
            "vs_market_mean": float(df["vs_market_gate"].mean()), "vs_market_sd": float(df["vs_market_gate"].std(ddof=1)),
            "n_boot": n_boot}


# ----------------------------------------------------------------------------------------
# Results log and the single final run
# ----------------------------------------------------------------------------------------
_DIFF_COLUMNS = {"vs_always_direct": "diff_vs_direct_method_minus_ref",
                 "vs_uncertainty_gate": "diff_vs_gate_method_minus_ref",
                 "vs_random_matched": "diff_vs_random_method_minus_ref",
                 "vs_market_gate": "diff_vs_market_method_minus_ref"}
LOG_COLUMNS = (["timestamp", "look_no", "name", "owner", "stage", "config_hash", "code_hash", "fold_seed", "n_boot",
                "fraction", "brier", "route_rate", "agent_cost"]
               + [c + suffix for c in _DIFF_COLUMNS.values() for suffix in ("", "_lo", "_hi")]
               + ["verdict", "n_features", "notes", "extra"])
# Column guide: every ``diff_*`` column is mean Brier of the METHOD MINUS the named reference (negative = method
# better) with its question-clustered 95 % CI (_lo, _hi). ``look_no`` counts validation looks (final rows).


def _read_log(path: Path) -> pd.DataFrame | None:
    if not (path.exists() and path.stat().st_size > 0):
        return None
    with path.open(newline="") as f:
        header = next(csv.reader(f), None)
    if header != LOG_COLUMNS:
        raise ValueError(f"{path} was written with a different column layout, so rows cannot be appended safely.\n"
                         f"  expected: {LOG_COLUMNS}\n  found   : {header}\n"
                         f"Move the old file aside (e.g. rename it to experiments_old.csv) and run again; "
                         f"the log is append-only and is never overwritten.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def log_result(name: str, owner: str, summary_dict: dict, path: str | Path | None = None,
               notes: str = "", final: bool = False) -> Path:
    """Append one row to the shared results log (created, with header, if missing; never overwritten).

    ``path=None`` means ``results/experiments.csv`` next to this module (independent of the working
    directory). ``summary_dict`` is ``cross_validate(...)["summary"]`` (or the one from :func:`final_run`).
    ``stage`` is ``"cv"`` or ``"final"``; final rows get the next ``look_no`` (global count of validation
    looks). Keys not in the log columns are stored as JSON in ``extra``. An exact duplicate of an
    existing row (same owner, name, stage, config hash, fraction and Brier) is skipped with a warning.
    Log every experiment, including the bad ones. The file is merged with ``merge=union`` (see
    ``.gitattributes``) so parallel branches can both append.
    """
    path = Path(DEFAULT_LOG if path is None else path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_log(path)
    stage = "final" if final else "cv"
    row = {c: "" for c in LOG_COLUMNS}
    renamed = {}
    for key, column in _DIFF_COLUMNS.items():
        for suffix, skey in (("", key), ("_lo", key + "_lo"), ("_hi", key + "_hi")):
            if skey in summary_dict:
                renamed[column + suffix] = summary_dict[skey]
    consumed = {k for key in _DIFF_COLUMNS for k in (key, key + "_lo", key + "_hi")}
    extra = {k: v for k, v in summary_dict.items() if k not in LOG_COLUMNS and k not in consumed}
    row.update({k: v for k, v in summary_dict.items() if k in LOG_COLUMNS})
    row.update(renamed)
    look = ""
    if final:
        look = 1 + (0 if existing is None else int((existing["stage"] == "final").sum()))
    row.update(timestamp=_dt.datetime.now().isoformat(timespec="seconds"), look_no=look, name=name, owner=owner,
               stage=stage, notes=notes, code_hash=_code_hash(), extra=json.dumps(extra, default=float) if extra else "")
    if existing is not None:
        same = existing[(existing["owner"] == owner) & (existing["name"] == name) & (existing["stage"] == stage)
                        & (existing["config_hash"] == str(row["config_hash"]))
                        & (existing["fraction"] == str(row["fraction"])) & (existing["brier"] == str(row["brier"]))]
        if len(same):
            warnings.warn(f"log_result: identical row for owner={owner!r}, name={name!r} already in {path}; skipped.")
            return path
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if existing is None:
            writer.writeheader()
        writer.writerow(row)
    return path


def final_run(method_factory: Callable[[], RouterMethod], train: pd.DataFrame, validation: pd.DataFrame,
              final: bool = False, fraction: float = PRIMARY_FRACTION, n_boot: int = 1000,
              name: str | None = None, owner: str = "unknown", notes: str = "",
              log_path: str | Path | None = "default", use_market: bool = False) -> dict:
    """ONE evaluation on the validation set, for the method you already chose on train CV.

    Refuses (``RuntimeError``) unless ``final=True``. ``train`` must be the train split and
    ``validation`` the validation split (else ``ValueError``). The once-only rule is an
    HONOR-SYSTEM convention: a second final run is refused when the log already holds a ``final`` row
    with the same owner + name, or the same owner + method-source/parameter hash; renaming the method or
    editing its code bypasses it, so please do not. Each validation look gets a global number
    (``look_no``) that is printed and logged. ``log_path="default"`` writes to the shared log
    (``results/experiments.csv`` next to this module); ``log_path=None`` skips logging and prints a loud
    warning (the look is then NOT counted anywhere). Validation results must never be used to choose
    between methods or hyper-parameters.

    Fits on a copy of ``train``, scores ``validation`` (outcomes stripped), returns the same dict layout
    as :func:`cross_validate` (with ``scores`` instead of ``oof_scores``, no ``folds``) and logs it with
    stage ``final``.
    """
    if not final:
        raise RuntimeError("final_run touches the VALIDATION set, which must not be used to choose methods. "
                           "Pick your method with cross_validate() on train, then call final_run(..., final=True) once.")
    _require_split(train, "train", "final_run (train argument)")
    _require_split(validation, "validation", "final_run (validation argument)")
    created: list = []
    probe = _new_method(method_factory, created)
    name = name or getattr(probe, "name", type(probe).__name__)
    chash = _config_hash(probe) + ("+market" if use_market else "")
    path = DEFAULT_LOG if log_path == "default" else (None if log_path is None else Path(log_path))
    look = "unknown (not logged)"
    if path is not None:
        log = _read_log(path)
        if log is not None:
            finals = log[log["stage"] == "final"]
            clash = finals[(finals["owner"] == owner) & ((finals["name"] == name) | (finals["config_hash"] == chash))]
            if len(clash):
                raise RuntimeError(f"A final (validation) run for owner='{owner}', name='{name}' (or this exact method "
                                   f"code + parameters) is already logged in {path}. The validation set may only be "
                                   f"used once per method (honor system: renaming does not make it a new method).")
            look = len(finals) + 1
        else:
            look = 1
    else:
        warnings.warn("final_run(log_path=None): this validation look is NOT logged or counted. "
                      "Use the shared log so the team can see how often validation was used.", stacklevel=2)
        print("!!! WARNING: validation look not logged (log_path=None) !!!")
    print(f"Validation look #{look} (method {name!r}, owner {owner!r})")
    method = _fit_method(probe, train, "final_run fit", use_market)
    scores = _score_method(method, validation, "final_run validation", use_market)
    route = route_top_fraction(validation, scores, fraction)
    comp = _compare(validation, route, fraction, n_boot, SEED)
    summary = _summary(comp, fraction, float(getattr(method, "n_features_", float("nan"))),
                       {"config_hash": chash, "n_boot": n_boot, "fold_seed": "n/a", "use_market": use_market,
                        "encoding": _encoding(validation)})
    if path is not None:
        log_result(name, owner, summary, path, notes=notes, final=True)
    return {"scores": scores, "route": route, "look_no": look, **comp, "summary": summary}
