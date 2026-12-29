"""Shared helpers for the UNSW-NB15 intrusion-detection project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "label"                     # 0 = normal, 1 = attack
NOT_FEATURES = ["id", "attack_cat"]  # row counter + leaky attack type
SKEW_LIMIT = 5.0                     # columns more skewed than this get log1p
SEED = 42


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path).drop(columns=["id"])


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in NOT_FEATURES + [TARGET]]


def row_keys(df: pd.DataFrame) -> pd.Series:
    """One hash per row over all feature columns (used to detect duplicates)."""
    return pd.util.hash_pandas_object(df[feature_columns(df)], index=False)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num = X.drop(columns=cat_cols)
    skewed = num.columns[(num.skew() > SKEW_LIMIT) & (num.min() >= 0)].tolist()
    normal = [c for c in num.columns if c not in skewed]
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())])
    return ColumnTransformer([
        ("skewed", log_scale, skewed),
        ("num", StandardScaler(), normal),
        # rare and unseen categories are collapsed into one "infrequent" bucket
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=0.005, sparse_output=False), cat_cols),
    ])


# ---- final-model helpers (used by train.py and predict.py) -----------------
TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]  # testbed artefacts
FALSE_ALARM_TARGET = 0.05


def deployable_features(cols: list) -> list:
    """Per-flow features only: no TTL artefacts, no 'last 100 connections' counters."""
    return [c for c in cols if c not in TTL_FEATURES and not c.startswith("ct_")]


def threshold_for_false_alarm(y, proba, target: float = FALSE_ALARM_TARGET) -> float:
    """Lowest decision threshold whose false-alarm rate on (y, proba) is <= target."""
    from sklearn.metrics import roc_curve
    fpr, _, thr = roc_curve(y, proba)
    t = float(thr[np.where(fpr <= target)[0][-1]])
    return t if np.isfinite(t) else float(np.max(proba)) + 1e-9
