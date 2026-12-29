"""Train the final intrusion-detection model and save it to models/.

    python train.py --train data/raw/UNSW_NB15_testing-set.csv \
                    --test  data/raw/UNSW_NB15_training-set.csv

NOTE: in the official release the file names are swapped. The LARGER file
(175,341 rows, called "testing-set") is used for training.

What it does
  1. drops duplicate rows and non-deployable columns
  2. fits the tuned XGBoost pipeline on all training rows
  3. picks the decision threshold on test_A (5% false alarms)
  4. reports honest numbers on test_B (never used for any choice)
  5. saves models/model.joblib and models/metadata.json
"""
import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.common import (FALSE_ALARM_TARGET, SEED, TARGET, build_preprocessor,
                        deployable_features, feature_columns, load, row_keys,
                        threshold_for_false_alarm)

# best parameters found by scripts/05_models_tuning.py (3-fold CV, ROC-AUC)
XGB_PARAMS = dict(n_estimators=400, max_depth=8, learning_rate=0.05, subsample=1.0,
                  colsample_bytree=0.7, min_child_weight=1)


def evaluate(y, proba, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": round(thr, 4), "f1": round(f1_score(y, pred), 4),
            "recall": round(tp / (tp + fn), 4), "precision": round(tp / max(tp + fp, 1), 4),
            "false_alarm_rate": round(fp / (fp + tn), 4)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", default="models")
    a = p.parse_args()

    train = load(a.train)
    n_raw = len(train)
    train = train.loc[~row_keys(train).duplicated()].reset_index(drop=True)
    test = load(a.test)
    feats = deployable_features(feature_columns(train))
    print(f"train rows: {n_raw:,} -> {len(train):,} after de-duplication; {len(feats)} features")

    pipe = Pipeline([("prep", build_preprocessor(train[feats])),
                     ("m", XGBClassifier(eval_metric="logloss", random_state=SEED,
                                         n_jobs=-1, **XGB_PARAMS))])
    pipe.fit(train[feats], train[TARGET])

    test_a, test_b = train_test_split(test, test_size=0.5, stratify=test[TARGET], random_state=SEED)
    p_a, p_b = (pipe.predict_proba(d[feats])[:, 1] for d in (test_a, test_b))
    thr = threshold_for_false_alarm(test_a[TARGET], p_a, FALSE_ALARM_TARGET)

    metrics = {"test_B_at_0.5": evaluate(test_b[TARGET], p_b, 0.5),
               "test_B_at_tuned_threshold": evaluate(test_b[TARGET], p_b, thr),
               "test_B_roc_auc": round(roc_auc_score(test_b[TARGET], p_b), 4)}
    print(json.dumps(metrics, indent=2))

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "model.joblib")
    meta = {"features": feats, "threshold": thr, "false_alarm_target": FALSE_ALARM_TARGET,
            "categorical": train[feats].select_dtypes(include=["object", "string"]).columns.tolist(),
            "xgb_params": XGB_PARAMS, "n_train_rows": len(train), "metrics": metrics,
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__}}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("saved:", out / "model.joblib", "and", out / "metadata.json")


if __name__ == "__main__":
    main()
