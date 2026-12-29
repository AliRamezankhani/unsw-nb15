"""Web service: POST one network flow, get back an attack probability.

    uvicorn predict:app --host 0.0.0.0 --port 8000
    # docs: http://localhost:8000/docs
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Body, FastAPI, HTTPException

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))

app = FastAPI(title="UNSW-NB15 intrusion detection",
              description="Predicts whether a single network flow is an attack.")


@lru_cache(maxsize=1)
def load_model():
    pipe = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    return pipe, meta


def predict_flow(flow: dict, threshold: float | None = None) -> dict:
    pipe, meta = load_model()
    missing = [f for f in meta["features"] if f not in flow]
    if missing:
        raise ValueError(f"missing features: {missing}")
    X = pd.DataFrame([{f: flow[f] for f in meta["features"]}])  # extra keys are ignored
    proba = float(pipe.predict_proba(X)[0, 1])
    thr = meta["threshold"] if threshold is None else threshold
    return {"attack_probability": round(proba, 4), "is_attack": proba >= thr,
            "threshold_used": round(thr, 4)}


@app.get("/health")
def health():
    _, meta = load_model()
    return {"status": "ok", "n_features": len(meta["features"]),
            "default_threshold": round(meta["threshold"], 4)}


@app.get("/features")
def features():
    """Names of the features a request must contain."""
    return {"features": load_model()[1]["features"]}


@app.post("/predict")
def predict(flow: dict = Body(...), threshold: float | None = None):
    """Body: JSON object with the features. Optional query ?threshold=0.5 overrides the default."""
    try:
        return predict_flow(flow, threshold)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:  # wrong types, unknown categories in odd formats, ...
        raise HTTPException(status_code=422, detail=f"could not score this flow: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
