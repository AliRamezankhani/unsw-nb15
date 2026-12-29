"""Step 5: tune several models, then calibrate the decision threshold.

Selection rules (to avoid fooling ourselves):
  * hyper-parameters   -> 3-fold CV on the fit part of train (ROC-AUC)
  * model + threshold  -> test_A
  * final numbers      -> test_B (never used for any choice)

Usage:
    python scripts/05_models_tuning.py \
        --train data/raw/UNSW_NB15_testing-set.csv \
        --test  data/raw/UNSW_NB15_training-set.csv
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform  # noqa: F401  (kept for easy extension)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TARGET, build_preprocessor, feature_columns, load, row_keys  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

DROP = ["sttl", "dttl", "ct_state_ttl"]   # TTL-based, testbed artefacts
FALSE_ALARM_TARGET = 0.05


def select_features(cols: list) -> list:
    return [c for c in cols if c not in DROP and not c.startswith("ct_")]


def search_spaces() -> dict:
    return {
        "logistic_regression": (LogisticRegression(max_iter=3000),
                                {"C": [0.01, 0.1, 1, 10, 100]}),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED),
                          {"max_depth": [6, 10, 16, None], "min_samples_leaf": [1, 5, 20]}),
        "random_forest": (RandomForestClassifier(random_state=SEED, n_jobs=-1),
                          {"n_estimators": [200, 400], "max_depth": [12, 20, None],
                           "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}),
        "xgboost": (XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
                    {"n_estimators": [200, 400], "max_depth": [4, 6, 8],
                     "learning_rate": [0.05, 0.1, 0.2], "subsample": [0.7, 1.0],
                     "colsample_bytree": [0.7, 1.0], "min_child_weight": [1, 5]}),
    }


def threshold_for_false_alarm(y, proba, target: float) -> float:
    """Lowest threshold whose false-alarm rate on y is <= target."""
    fpr, tpr, thr = roc_curve(y, proba)
    ok = np.where(fpr <= target)[0]
    t = float(thr[ok[-1]])
    # roc_curve starts with +inf (nothing flagged); fall back to just above the max score
    return t if np.isfinite(t) else float(proba.max()) + 1e-9


def report(y, proba, thr: float) -> dict:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"f1": f1_score(y, pred), "recall": tp / (tp + fn), "false_alarm": fp / (fp + tn),
            "precision": tp / max(tp + fp, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--n-iter", type=int, default=8, help="random-search iterations per model")
    a = p.parse_args()

    train = load(a.train)
    train = train.loc[~row_keys(train).duplicated()].reset_index(drop=True)
    test = load(a.test)
    feats = select_features(feature_columns(train))
    print(f"using {len(feats)} features")

    tr, va = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
    test_a, test_b = train_test_split(test, test_size=0.5, stratify=test[TARGET], random_state=SEED)

    rows, best_params, fitted = [], {}, {}
    for name, (model, grid) in search_spaces().items():
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        pipe = Pipeline([("prep", build_preprocessor(tr[feats])), ("m", model)])
        search = RandomizedSearchCV(pipe, {f"m__{k}": v for k, v in grid.items()},
                                    n_iter=min(a.n_iter, n_combos), cv=3, scoring="roc_auc",
                                    random_state=SEED, n_jobs=1, refit=True)
        search.fit(tr[feats], tr[TARGET])
        best_params[name] = {k.replace("m__", ""): v for k, v in search.best_params_.items()}
        fitted[name] = search.best_estimator_
        print(f"{name}: cv_auc={search.best_score_:.4f} {best_params[name]}")

        pr = {s: fitted[name].predict_proba(df[feats])[:, 1]
              for s, df in (("val", va), ("A", test_a), ("B", test_b))}
        thr = threshold_for_false_alarm(test_a[TARGET], pr["A"], FALSE_ALARM_TARGET)
        r05, rcal = report(test_b[TARGET], pr["B"], 0.5), report(test_b[TARGET], pr["B"], thr)
        rows.append({"model": name, "cv_auc": search.best_score_,
                     "val_auc": roc_auc_score(va[TARGET], pr["val"]),
                     "testA_auc": roc_auc_score(test_a[TARGET], pr["A"]),
                     "testB_auc": roc_auc_score(test_b[TARGET], pr["B"]),
                     "thr_from_A": thr,
                     "B_f1@0.5": r05["f1"], "B_recall@0.5": r05["recall"], "B_FA@0.5": r05["false_alarm"],
                     "B_f1@thr": rcal["f1"], "B_recall@thr": rcal["recall"], "B_FA@thr": rcal["false_alarm"]})

    res = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n", res.to_string(index=False))
    best = res.sort_values("testA_auc", ascending=False).iloc[0]
    print(f"\nbest model by test_A AUC: {best['model']}  threshold={best['thr_from_A']}")

    Path("reports").mkdir(exist_ok=True)
    res.to_csv("reports/model_comparison.csv", index=False)
    Path("reports/best_params.json").write_text(json.dumps(best_params, indent=2, default=str))


if __name__ == "__main__":
    main()
