#!/usr/bin/env python3
"""Fit a simple structured baseline and create a hidden-test submission."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from evaluate_development import baseline_table, top_fraction_decision


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "baseline_output"

NUMERIC = [
    "is_augmented", "question_word_count", "question_char_count",
    "external_market_probability", "external_market_uncertainty", "p_direct",
    "direct_uncertainty", "direct_market_disagreement", "yhat_direct",
    "parsable_direct", "direct_probability_semantics_override",
    "direct_agent_cost", "direct_filter_cost", "direct_total_cost",
    "direct_completion_tokens", "direct_prompt_tokens", "direct_reasoning_tokens",
    "direct_tool_calls", "direct_llm_calls", "direct_response_word_count",
    "direct_response_char_count", "direct_response_url_count",
]
CATEGORICAL = ["model", "source"]


def make_pipeline(alpha: float) -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    features = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("features", features), ("model", Ridge(alpha=alpha))])


def main() -> None:
    train = pd.read_csv(DATA / "routing_train.csv")
    validation = pd.read_csv(DATA / "routing_validation.csv")
    test = pd.read_csv(DATA / "routing_test_features.csv")
    target = "brier_improvement"

    candidates = []
    for alpha in (0.1, 1.0, 10.0, 100.0):
        model = make_pipeline(alpha)
        model.fit(train, train[target])
        prediction = model.predict(validation)
        candidates.append((mean_squared_error(validation[target], prediction), alpha, model, prediction))
    candidates.sort(key=lambda item: item[0])
    validation_mse, alpha, selected, validation_prediction = candidates[0]

    print(f"Selected ridge alpha={alpha:g}; validation MSE={validation_mse:.6f}")
    print(baseline_table(validation, validation_prediction).round(6).to_string())

    development = pd.concat([train, validation], ignore_index=True)
    final_model = make_pipeline(alpha)
    final_model.fit(development, development[target])
    test_prediction = final_model.predict(test)
    test_route = top_fraction_decision(test, test_prediction, 0.20)

    template = pd.read_csv(DATA / "submission_template.csv")
    assert template["row_id"].tolist() == test["row_id"].tolist()
    template["predicted_brier_improvement"] = test_prediction
    template["routing_score"] = test_prediction
    template["route_at_primary_budget"] = test_route
    OUTPUT.mkdir(exist_ok=True)
    output_path = OUTPUT / "ridge_submission.csv"
    template.to_csv(output_path, index=False)
    print("Wrote", output_path)


if __name__ == "__main__":
    main()

