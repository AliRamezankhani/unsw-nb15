"""Step 2: data preparation and baseline models for UNSW-NB15.

IMPORTANT: in the official release the file *names* are swapped relative to the
paper. The larger file (175,341 rows, named "testing-set") is used for TRAINING,
the smaller one (82,332 rows, named "training-set") is the final TEST set.

Usage:
    python scripts/02_baseline.py \
        --train data/raw/UNSW_NB15_testing-set.csv \
        --test  data/raw/UNSW_NB15_training-set.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (NOT_FEATURES, SEED, TARGET, build_preprocessor,  # noqa: E402
                        feature_columns, load, row_keys)



def metrics(y, proba, name: str) -> dict:
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"set": name,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba) if len(set(y)) > 1 else float("nan"),
            "false_alarm_rate": fp / (fp + tn)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="the LARGER file (175k rows)")
    p.add_argument("--test", required=True, help="the SMALLER file (82k rows)")
    a = p.parse_args()

    train_full, test = load(a.train), load(a.test)
    print(f"train file rows: {len(train_full):,}   test file rows: {len(test):,}")

    # 1) remove exact duplicates inside train BEFORE splitting
    before = len(train_full)
    train_full = train_full.loc[~row_keys(train_full).duplicated()].reset_index(drop=True)
    print(f"train after dropping duplicates: {len(train_full):,} (removed {before - len(train_full):,})")

    # 2) how many test rows also exist in train?
    seen = row_keys(test).isin(set(row_keys(train_full)))
    print(f"test rows identical to a train row: {seen.sum():,} ({seen.mean():.1%})")

    # 3) split train into fit / validation (stratified)
    feats = feature_columns(train_full)
    X_tr, X_va, y_tr, y_va = train_test_split(
        train_full[feats], train_full[TARGET], test_size=0.2,
        stratify=train_full[TARGET], random_state=SEED)

    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "xgboost_default": XGBClassifier(n_estimators=300, eval_metric="logloss",
                                         random_state=SEED, n_jobs=-1),
    }
    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X_tr)), ("model", model)])
        pipe.fit(X_tr, y_tr)
        for label, X, y in (("validation", X_va, y_va),
                            ("test (all)", test[feats], test[TARGET]),
                            ("test (unseen rows only)", test.loc[~seen, feats], test.loc[~seen, TARGET])):
            rows.append({"model": name, **metrics(y, pipe.predict_proba(X)[:, 1], label)})

    result = pd.DataFrame(rows).round(3)
    print("\n", result.to_string(index=False))


if __name__ == "__main__":
    main()
