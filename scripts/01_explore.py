"""Step 1: first look at the UNSW-NB15 train/test files.

Usage:
    python scripts/01_explore.py --train data/raw/UNSW_NB15_training-set.csv \
                                 --test  data/raw/UNSW_NB15_testing-set.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no GUI needed, we only save figures
import matplotlib.pyplot as plt
import pandas as pd

TARGET = "label"       # 0 = normal, 1 = attack
LEAKY = ["attack_cat"]  # attack type: it reveals the answer, never use as a feature
DROP = ["id"]           # just a row counter


def describe(df: pd.DataFrame, name: str) -> None:
    print(f"\n=== {name} ===")
    print("shape:", df.shape)
    print("missing values (total):", int(df.isna().sum().sum()))
    print("duplicated rows (ignoring id):", int(df.drop(columns=DROP, errors="ignore").duplicated().sum()))
    print("label share:\n", df[TARGET].value_counts(normalize=True).round(3).to_string())
    print("attack_cat counts:\n", df["attack_cat"].value_counts().to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", default="reports/figures")
    a = p.parse_args()

    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    describe(train, f"train file: {Path(a.train).name}")
    describe(test, f"test file:  {Path(a.test).name}")

    print("\nsame columns in both files:", list(train.columns) == list(test.columns))

    cat_cols = train.select_dtypes(include=["object", "string"]).columns.drop(LEAKY)
    print("\ncategorical columns and number of unique values:")
    for c in cat_cols:
        print(f"  {c}: train={train[c].nunique()} test={test[c].nunique()}, "
              f"only in test: {sorted(set(test[c]) - set(train[c]))}")

    num = train.select_dtypes("number").drop(columns=[TARGET] + DROP)
    print("\nnumeric columns:", num.shape[1])
    print("most skewed columns (skew):\n", num.skew().sort_values(ascending=False).head(8).round(1).to_string())

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for axis, df, name in zip(ax, (train, test), ("train", "test")):
        df["attack_cat"].value_counts().plot.barh(ax=axis, title=f"attack_cat ({name})")
    plt.tight_layout(); plt.savefig(out / "attack_cat_train_vs_test.png", dpi=120)
    print("\nsaved:", out / "attack_cat_train_vs_test.png")


if __name__ == "__main__":
    main()
