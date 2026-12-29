"""Step 3: EDA figures + adversarial validation (why do train and test differ?).

Usage:
    python scripts/03_eda.py --train data/raw/UNSW_NB15_testing-set.csv \
                             --test  data/raw/UNSW_NB15_training-set.csv
Outputs: reports/figures/*.png and reports/eda_summary.txt
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TARGET, build_preprocessor, feature_columns, load, row_keys  # noqa: E402

KEY_FEATURES = ["dur", "sbytes", "dbytes", "rate", "sttl", "ct_state_ttl"]


def save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)
    print("saved", out / name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True, help="the LARGER file")
    p.add_argument("--test", required=True, help="the SMALLER file")
    p.add_argument("--out", default="reports")
    a = p.parse_args()
    out = Path(a.out) / "figures"; out.mkdir(parents=True, exist_ok=True)
    summary = []

    train = load(a.train)
    train = train.loc[~row_keys(train).duplicated()].reset_index(drop=True)
    test = load(a.test)
    feats = feature_columns(train)

    # 1) class balance, after de-duplication
    share = pd.DataFrame({"train (dedup)": train[TARGET].value_counts(normalize=True),
                          "test": test[TARGET].value_counts(normalize=True)}).T
    share.columns = ["normal", "attack"]
    fig, ax = plt.subplots(figsize=(5, 3)); share.plot.bar(stacked=True, ax=ax, rot=0)
    ax.set_title("Share of normal vs attack"); save(fig, out, "01_class_balance.png")
    summary.append("class share:\n" + share.round(3).to_string())

    # 2) attack types, share inside each file
    cat = pd.DataFrame({"train (dedup)": train["attack_cat"].value_counts(normalize=True),
                        "test": test["attack_cat"].value_counts(normalize=True)})
    fig, ax = plt.subplots(figsize=(7, 4)); cat.plot.barh(ax=ax)
    ax.set_title("attack_cat share per file"); save(fig, out, "02_attack_cat_share.png")

    # 3) key features by label (log1p scale because of heavy tails)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, col in zip(axes.ravel(), KEY_FEATURES):
        for lab, name in ((0, "normal"), (1, "attack")):
            ax.hist(np.log1p(train.loc[train[TARGET] == lab, col].clip(lower=0)),
                    bins=40, alpha=0.55, label=name, density=True)
        ax.set_title(f"log1p({col})")
    axes[0, 0].legend(); save(fig, out, "03_key_features_by_label.png")

    # 4) correlation with the target (numeric columns only)
    num = train.select_dtypes("number")
    corr = num.corr(method="spearman")[TARGET].drop(TARGET).sort_values()
    top = pd.concat([corr.head(8), corr.tail(8)])
    fig, ax = plt.subplots(figsize=(6, 5)); top.plot.barh(ax=ax)
    ax.set_title("Spearman correlation with label"); save(fig, out, "04_corr_with_label.png")
    summary.append("top |spearman| with label:\n" + top.round(3).to_string())

    # 5) which features separate normal from attack (XGBoost gain)
    pre = build_preprocessor(train[feats])
    Xt = pre.fit_transform(train[feats]); names = pre.get_feature_names_out()
    imp = pd.Series(XGBClassifier(n_estimators=150, random_state=SEED, n_jobs=-1)
                    .fit(Xt, train[TARGET]).feature_importances_, index=names)
    imp = imp.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 5)); imp.plot.barh(ax=ax)
    ax.set_title("XGBoost feature importance (label)"); save(fig, out, "05_feature_importance.png")
    summary.append("top features for label:\n" + imp[::-1].round(3).to_string())

    # 6) adversarial validation: can a model tell train rows from test rows?
    n = min(30_000, len(train), len(test))
    mix = pd.concat([train[feats].sample(n, random_state=SEED).assign(is_test=0),
                     test[feats].sample(n, random_state=SEED).assign(is_test=1)],
                    ignore_index=True)
    pipe = Pipeline([("prep", build_preprocessor(mix[feats])),
                     ("m", XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))])
    proba = cross_val_predict(pipe, mix[feats], mix["is_test"], cv=3, method="predict_proba")[:, 1]
    auc = roc_auc_score(mix["is_test"], proba)
    pre = build_preprocessor(mix[feats]); Xm = pre.fit_transform(mix[feats])
    adv = pd.Series(XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
                    .fit(Xm, mix["is_test"]).feature_importances_,
                    index=pre.get_feature_names_out()).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(6, 5)); adv.plot.barh(ax=ax)
    ax.set_title(f"Adversarial validation (AUC={auc:.3f})"); save(fig, out, "06_adversarial.png")
    summary.append(f"adversarial AUC (0.5 = no shift, 1.0 = totally different): {auc:.3f}\n"
                   "features that reveal 'test':\n" + adv[::-1].round(3).to_string())

    (Path(a.out) / "eda_summary.txt").write_text("\n\n".join(summary))
    print("\n\n".join(summary))


if __name__ == "__main__":
    main()
