"""Feature-type-aware, fold-safe feature engineering for P1 (round 2). Not a method itself (underscore file).

Two things live here:

* ``FEATURE_SPEC``: the inventory of every column of the data package (type, whether it may be used as a
  predictor and why, special values, encoding). ``experiments/p1_eda.py`` turns it into the feature
  inventory table and adds the measured missingness and special-value counts.
* ``P1Features``: a transformer with a strict ``fit`` / ``transform`` split. Every statistic (category
  levels, means, standard deviations, per-model centring, text vocabulary) is estimated in ``fit`` on the
  training fold only and then applied unchanged to other rows.

Feature groups (combined into the nested feature sets ``FEATURE_SETS``):

=========  ==================================================================================================
core       logit(p_direct) (clipped to [0.01, 0.99]), direct_uncertainty, one-hot model
special    indicators for special codes: unparseable (p_direct = 0.5 sentinel), semantics override,
           extreme forecast (p_direct in {0, 1}), genuine 0.5 forecast, empty response text
meta       response metadata, log1p-transformed: agent cost (centred and scaled within model, because prices
           differ by model), prompt and completion tokens, reasoning tokens (reported by deepseek and gemini
           only; zero elsewhere means "not reported" and stays 0), word count; tool-call and LLM-call counts
           as indicators (``tools<2``, ``llm_calls=2``), filter cost (log1p) with a zero indicator
inter      per-model slopes of logit(p_direct), direct_uncertainty x tools<2, direct_uncertainty x log words
question   one-hot source, log1p question word count
text       SECONDARY: TF-IDF of question + response text, reduced by truncated SVD (fit on the fold)
=========  ==================================================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

EPS = 0.01                                     # clip for logit(p_direct); p in {0, 1} is flagged separately
MODELS = ["deepseek", "gemini", "mini", "nano", "sonnet"]
REASONING_MODELS = ["deepseek", "gemini"]     # the only models that report reasoning tokens (EDA, inventory)

# (type, predictor role, special values, encoding)
FEATURE_SPEC: dict[str, tuple[str, str, str, str]] = {
    "row_id": ("identifier", "forbidden: identifier", "-", "not used"),
    "question_id": ("identifier", "forbidden: identifier", "-", "not used"),
    "split_group_id": ("identifier", "forbidden: identifier; used for grouped folds and the bootstrap", "-", "not used"),
    "date_partition": ("ordinal (time)", "forbidden as predictor; used only to build LOPO / forward folds and the "
                       "routing blocks", "-", "not used"),
    "split": ("identifier", "forbidden: identifier", "-", "not used"),
    "model": ("categorical (5 levels)", "allowed", "-", "one-hot (core); per-model slopes (inter)"),
    "source": ("categorical (4 levels)", "allowed", "infer is rare (19 train rows)", "one-hot (question)"),
    "is_augmented": ("binary", "forbidden: supervisor decision (reveals how outcomes built the data)", "-", "never read"),
    "question": ("text", "allowed, SECONDARY only (data card)", "-", "TF-IDF + SVD (text)"),
    "direct_response_text": ("text", "allowed, SECONDARY only (data card)", "empty in 8 rows (missing text)",
                             "TF-IDF + SVD (text); emptiness via word count"),
    "question_word_count": ("count", "allowed", "-", "log1p (question)"),
    "question_char_count": ("count", "allowed but redundant", "-", "dropped: Spearman 0.91 with word count (EDA redundancy)"),
    "external_market_probability": ("continuous [0, 1]", "forbidden in primary: market (secondary only)", "-", "not used"),
    "external_market_uncertainty": ("continuous [0, 1]", "forbidden in primary: market (secondary only)", "-", "not used"),
    "direct_market_disagreement": ("continuous [0, 1]", "forbidden in primary: market (secondary only)", "-", "not used"),
    "p_direct": ("continuous probability", "allowed", "point masses at 0 and 1; 0.5 is the unparseable sentinel",
                 "logit with clip [0.01, 0.99] + indicators p_extreme, p_half_parsed, unparsed (core, special)"),
    "direct_uncertainty": ("continuous [0, 1]", "allowed (deterministic in p_direct)", "-", "as is (core)"),
    "yhat_direct": ("categorical code {-1, 0, 1}", "allowed but redundant", "-1 = unparseable",
                    "not used: equals 1[p_direct >= 0.5] when parsed; -1 duplicates parsable_direct"),
    "parsable_direct": ("binary", "allowed", "0 -> p_direct set to the 0.5 sentinel", "indicator unparsed (special)"),
    "direct_probability_semantics_override": ("binary", "allowed", "-", "indicator (special)"),
    "p_direct_paper_encoding": ("continuous probability", "sensitivity check only (paper encoding)", "-", "not used"),
    "direct_uncertainty_paper_encoding": ("continuous [0, 1]", "sensitivity check only (paper encoding)", "-", "not used"),
    "direct_encoding_disagreement": ("continuous [0, 1]", "sensitivity check only (derived from paper encoding)",
                                     "0 in 93% of rows", "not used"),
    "direct_agent_cost": ("continuous, USD, heavy right tail", "allowed", "price differs by model",
                          "log, centred and scaled within model (meta)"),
    "direct_filter_cost": ("continuous, USD, heavy right tail", "allowed", "0 = filter not charged (~7%)",
                           "log1p + zero indicator (meta)"),
    "direct_total_cost": ("continuous, USD", "allowed but redundant", "-", "dropped: agent + filter cost"),
    "direct_completion_tokens": ("count", "allowed", "-", "log1p (meta)"),
    "direct_prompt_tokens": ("count", "allowed", "-", "log1p (meta)"),
    "direct_reasoning_tokens": ("count", "allowed", "0 = not reported for mini, nano, sonnet (structural zero)",
                                "log1p for deepseek / gemini, 0 otherwise (meta)"),
    "direct_tool_calls": ("count {0, 1, 2}", "allowed", "-", "indicator tools<2 (meta); not a linear count"),
    "direct_llm_calls": ("count {2, 3}", "allowed", "2 only for gemini", "indicator llm_calls=2 (meta)"),
    "direct_response_word_count": ("count", "allowed", "0 = empty response text", "log1p + indicator empty_text"),
    "direct_response_char_count": ("count", "allowed but redundant", "0 = empty response text",
                                   "dropped: Spearman 0.99 with word count (EDA redundancy)"),
    "direct_response_url_count": ("count", "allowed but near-constant", "non-zero in 4 of 714 train rows",
                                  "dropped: no variance to learn from"),
}

GROUPS = ("core", "special", "meta", "inter", "question", "text")
FEATURE_SETS = {
    "F0": ("core",),
    "F1": ("core", "special", "meta"),
    "F2": ("core", "special", "meta", "inter"),
    "F3": ("core", "special", "meta", "inter", "question"),
    "F4": ("core", "special", "meta", "inter", "question", "text"),
}


def logit_p(f: pd.DataFrame) -> np.ndarray:
    """logit of p_direct clipped to [EPS, 1 - EPS]."""
    p = np.clip(f["p_direct"].to_numpy(float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _onehot(values, levels) -> pd.DataFrame:
    """One-hot columns of ``values`` for the given ``levels`` (unseen values -> all zeros)."""
    v = np.asarray(values).astype(str)
    return pd.DataFrame({lv: (v == lv).astype(float) for lv in levels})


def _core(f, st):
    """Core group: logit p_direct (clipped), direct_uncertainty and model one-hot."""
    d = pd.DataFrame({"logit_p": logit_p(f), "u": f["direct_uncertainty"].to_numpy(float)})
    return pd.concat([d, _onehot(f["model"], st["models"]).add_prefix("model=")], axis=1)


def _special(f, st):
    """Special-code indicators: unparsed sentinel, semantics override, p in {0, 1}, genuine 0.5, empty text."""
    p = f["p_direct"].to_numpy(float)
    parsed = f["parsable_direct"].to_numpy(float) == 1
    return pd.DataFrame({
        "unparsed": (~parsed).astype(float),
        "override": f["direct_probability_semantics_override"].to_numpy(float),
        "p_extreme": ((p <= 0) | (p >= 1)).astype(float),
        "p_half_parsed": ((p == 0.5) & parsed).astype(float),
        "empty_text": (f["direct_response_word_count"].to_numpy(float) == 0).astype(float),
    })


def _log_cost_within_model(f, st):
    """Log direct agent cost standardised by the training-fold mean and sd of its model."""
    lc = np.log(f["direct_agent_cost"].to_numpy(float))
    mu = f["model"].astype(str).map(st["cost_mu"]).fillna(st["cost_mu_all"]).to_numpy(float)
    sd = f["model"].astype(str).map(st["cost_sd"]).fillna(st["cost_sd_all"]).to_numpy(float)
    return (lc - mu) / sd


def _meta(f, st):
    """Response metadata: within-model cost, log tokens and words, tool and call indicators, filter cost."""
    reasoning = f["model"].astype(str).isin(REASONING_MODELS).to_numpy()
    return pd.DataFrame({
        "cost_within_model": _log_cost_within_model(f, st),
        "log_prompt": np.log1p(f["direct_prompt_tokens"].to_numpy(float)),
        "log_completion": np.log1p(f["direct_completion_tokens"].to_numpy(float)),
        "log_reasoning": np.where(reasoning, np.log1p(f["direct_reasoning_tokens"].to_numpy(float)), 0.0),
        "log_words": np.log1p(f["direct_response_word_count"].to_numpy(float)),
        "tools_lt2": (f["direct_tool_calls"].to_numpy(float) < 2).astype(float),
        "llm_calls_2": (f["direct_llm_calls"].to_numpy(float) == 2).astype(float),
        "log_filter": np.log1p(1000 * f["direct_filter_cost"].to_numpy(float)),
        "filter_zero": (f["direct_filter_cost"].to_numpy(float) == 0).astype(float),
    })


def _inter(f, st):
    """Interactions: per-model logit slopes and uncertainty x tools / response length."""
    z, u = logit_p(f), f["direct_uncertainty"].to_numpy(float)
    d = _onehot(f["model"], st["models"]).mul(z, axis=0).add_prefix("logit_p_x_")
    d["u_x_tools_lt2"] = u * (f["direct_tool_calls"].to_numpy(float) < 2)
    lw = np.log1p(f["direct_response_word_count"].to_numpy(float))
    d["u_x_log_words"] = u * (lw - st["lw_mu"])
    return d


def _question(f, st):
    """Question group: source one-hot and log question length."""
    d = _onehot(f["source"], st["sources"]).add_prefix("source=")
    d["log_qwords"] = np.log1p(f["question_word_count"].to_numpy(float))
    return d


def _text_strings(f) -> np.ndarray:
    """Question and direct-response text joined into one string per row (for TF-IDF)."""
    return (f["question"].fillna("").astype(str) + " " + f["direct_response_text"].fillna("").astype(str)).to_numpy()


BUILDERS = {"core": _core, "special": _special, "meta": _meta, "inter": _inter, "question": _question}


class P1Features:
    """Fold-safe feature builder for one feature set (``FEATURE_SETS`` key) or an explicit tuple of groups.

    Args:
        groups: a key of ``FEATURE_SETS`` (e.g. ``"F2"``) or a tuple of group names from ``GROUPS``.
        standardize: z-score every non-indicator column with the training mean / sd (clipped to +-5).
        text_dims: number of SVD components of the TF-IDF text block (``text`` group only).

    ``fit(frame)`` estimates all statistics on ``frame`` (the training fold); ``transform(frame)`` applies them.
    ``feature_names_`` lists the output columns; ``group_of_`` maps each column to its group.
    """

    def __init__(self, groups="F2", standardize: bool = True, text_dims: int = 20):
        self.groups = FEATURE_SETS[groups] if isinstance(groups, str) else tuple(groups)
        unknown = set(self.groups) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown feature groups {sorted(unknown)}")
        self.standardize, self.text_dims = standardize, text_dims

    def _fit_stats(self, f):
        """Fit the training-fold statistics (levels, centring, scaling) on ``f``."""
        lc = pd.Series(np.log(f["direct_agent_cost"].to_numpy(float)), index=f.index)
        by = lc.groupby(f["model"].astype(str))
        sd = by.std(ddof=0).replace(0, np.nan)
        return {"models": [m for m in MODELS if (f["model"].astype(str) == m).any()],
                "sources": sorted(f["source"].astype(str).unique()),
                "cost_mu": by.mean().to_dict(), "cost_sd": sd.fillna(lc.std(ddof=0) or 1.0).to_dict(),
                "cost_mu_all": float(lc.mean()), "cost_sd_all": float(lc.std(ddof=0) or 1.0),
                "lw_mu": float(np.log1p(f["direct_response_word_count"].to_numpy(float)).mean())}

    def _raw(self, f):
        """Unscaled feature matrix of the selected groups."""
        parts = [BUILDERS[g](f.reset_index(drop=True), self.st_) for g in self.groups if g != "text"]
        if "text" in self.groups:
            svd = self.svd_.transform(self.tfidf_.transform(_text_strings(f)))
            parts.append(pd.DataFrame(svd, columns=[f"text_svd{i}" for i in range(svd.shape[1])]))
        return pd.concat(parts, axis=1)

    def _fit_text(self, f):
        """Fit the TF-IDF vocabulary and the SVD projection on the training-fold text."""
        self.tfidf_ = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=3000, sublinear_tf=True,
                                      stop_words="english").fit(_text_strings(f))
        k = min(self.text_dims, len(self.tfidf_.vocabulary_) - 1)
        self.svd_ = TruncatedSVD(n_components=k, random_state=433).fit(self.tfidf_.transform(_text_strings(f)))

    def fit(self, frame: pd.DataFrame) -> "P1Features":
        """Estimate every statistic on ``frame`` (training rows only).

        Args:
            frame: training fold with the pre-routing columns.
        Returns:
            self.
        """
        self.st_ = self._fit_stats(frame)
        if "text" in self.groups:
            self._fit_text(frame)
        raw = self._raw(frame)
        binary = raw.isin([0.0, 1.0]).all()
        self.scale_cols_ = [c for c in raw.columns if not binary[c]] if self.standardize else []
        self.mu_ = raw[self.scale_cols_].mean()
        self.sd_ = raw[self.scale_cols_].std(ddof=0).replace(0, 1.0)
        self.feature_names_ = list(raw.columns)
        self.group_of_ = self._groups_of_columns(frame)
        self.n_features_ = len(self.feature_names_)
        return self

    def _groups_of_columns(self, frame):
        """Map each output column to its feature group."""
        out = {}
        for g in self.groups:
            cols = (self._raw_group(frame.head(5), g)).columns
            out.update({c: g for c in cols})
        return out

    def _raw_group(self, f, g):
        """Unscaled columns of one feature group ``g``."""
        if g == "text":
            return pd.DataFrame(columns=[f"text_svd{i}" for i in range(self.svd_.n_components)])
        return BUILDERS[g](f.reset_index(drop=True), self.st_)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the training statistics to ``frame``.

        Args:
            frame: any rows with the pre-routing columns (outcomes are never read).
        Returns:
            DataFrame with columns ``feature_names_`` (same order as at fit time), index reset.
        """
        raw = self._raw(frame).reindex(columns=self.feature_names_, fill_value=0.0)
        if self.scale_cols_:
            raw[self.scale_cols_] = ((raw[self.scale_cols_] - self.mu_) / self.sd_).clip(-5, 5)
        return raw

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Fit the training statistics on ``frame`` and return its features.

        Args:
            frame: training frame.

        Returns:
            DataFrame with columns ``feature_names_``.
        """
        return self.fit(frame).transform(frame)
