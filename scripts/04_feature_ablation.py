"""Step 4: which feature groups help or hurt when train and test differ?

Test file is split once into test_A (used to CHOOSE a feature set) and
test_B (only to REPORT the final number). Same seed => same split every run.

Usage:
    python scripts/04_feature_ablation.py \
        --train data/raw/UNSW_NB15_testing-set.csv \
        --test  data/raw/UNSW_NB15_training-set.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TARGET, build_preprocessor, feature_columns, load, row_keys  # noqa: E402

TTL = ["sttl", "dttl", "ct_state_ttl"]
TCP_RAW = ["stcpb", "dtcpb", "swin", "dwin"]


def feature_sets(feats: list) -> dict:
    ct = [c for c in feats if c.startswith("ct_")]
    drop = {
        "all_features": [],
        "no_ttl": TTL,
        "no_ct": ct,
        "no_ttl_no_ct": sorted(set(TTL + ct)),
        "behavioral_only": sorted(set(TTL + ct + TCP_RAW)),
    }
    return {name: [c for c in feats if c not in d] for name, d in drop.items()}


def score(y, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    fpr, tpr, _ = roc_curve(y, proba)
    return {"f1": f1_score(y, pred), "recall": tp / (tp + fn),
            "false_alarm": fp / (fp + tn), "auc": roc_auc_score(y, proba),
            "recall@5%FA": float(tpr[fpr <= 0.05].max())}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--test", required=True)
    a = p.parse_args()

    train = load(a.train)
    train = train.loc[~row_keys(train).duplicated()].reset_index(drop=True)
    test = load(a.test)
    feats = feature_columns(train)

    tr, va = train_test_split(train, test_size=0.2, stratify=train[TARGET], random_state=SEED)
    test_a, test_b = train_test_split(test, test_size=0.5, stratify=test[TARGET], random_state=SEED)
    print(f"fit={len(tr):,}  validation={len(va):,}  test_A={len(test_a):,}  test_B={len(test_b):,}")

    rows = []
    for name, cols in feature_sets(feats).items():
        pipe = Pipeline([("prep", build_preprocessor(tr[cols])),
                         ("m", XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                                             eval_metric="logloss", random_state=SEED, n_jobs=-1))])
        pipe.fit(tr[cols], tr[TARGET])
        for label, df in (("validation", va), ("test_A", test_a), ("test_B", test_b)):
            rows.append({"features": f"{name} ({len(cols)})", "set": label,
                         **score(df[TARGET], pipe.predict_proba(df[cols])[:, 1])})

    res = pd.DataFrame(rows).round(3)
    print("\n", res.to_string(index=False))
    Path("reports").mkdir(exist_ok=True)
    res.to_csv("reports/ablation_results.csv", index=False)
    print("\nChoose the feature set using test_A only; report test_B for the chosen one.")


if __name__ == "__main__":
    main()
