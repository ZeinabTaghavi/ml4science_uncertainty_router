#!/usr/bin/env python3
"""Check the fixed split and the hidden-test information boundary."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main() -> None:
    train = pd.read_csv(DATA / "routing_train.csv")
    validation = pd.read_csv(DATA / "routing_validation.csv")
    test = pd.read_csv(DATA / "routing_test_features.csv")
    dictionary = pd.read_csv(DATA / "data_dictionary.csv")
    withheld = set(dictionary.loc[
        dictionary["role"].isin(["target", "evaluation_only"]), "column"
    ])
    assert not (withheld & set(test.columns)), "Test file contains withheld columns"
    assert set(train["split_group_id"]).isdisjoint(validation["split_group_id"])
    assert set(train["split_group_id"]).isdisjoint(test["split_group_id"])
    assert set(validation["split_group_id"]).isdisjoint(test["split_group_id"])
    assert train["row_id"].is_unique and validation["row_id"].is_unique and test["row_id"].is_unique
    assert (len(train), len(validation), len(test)) == (714, 170, 215)
    assert (
        train["split_group_id"].nunique(),
        validation["split_group_id"].nunique(),
        test["split_group_id"].nunique(),
    ) == (151, 34, 43)
    print("Leakage checks passed.")
    print("Rows:", {"train": len(train), "validation": len(validation), "test": len(test)})
    print("Questions:", {
        "train": train["split_group_id"].nunique(),
        "validation": validation["split_group_id"].nunique(),
        "test": test["split_group_id"].nunique(),
    })


if __name__ == "__main__":
    main()

