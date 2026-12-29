"""Write two example requests (one normal flow, one attack) from the test file.

    python scripts/make_sample_request.py --test data/raw/UNSW_NB15_training-set.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import SEED, TARGET, deployable_features, feature_columns, load  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--test", required=True)
p.add_argument("--out", default="examples")
a = p.parse_args()

df = load(a.test)
feats = deployable_features(feature_columns(df))
out = Path(a.out); out.mkdir(exist_ok=True)
for label, name in ((0, "normal"), (1, "attack")):
    row = df[df[TARGET] == label].sample(1, random_state=SEED).iloc[0]
    (out / f"{name}_flow.json").write_text(
        json.dumps({f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in feats}, indent=2))
    print("wrote", out / f"{name}_flow.json", "| attack_cat:", row["attack_cat"])
