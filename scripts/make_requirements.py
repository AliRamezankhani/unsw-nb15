"""Write requirements.txt (everything) and requirements-serve.txt (web service only),
pinned to the versions installed in THIS environment.

Why pin? A pickled scikit-learn / XGBoost model only loads reliably with the same
library versions it was trained with, so the Docker image must match your venv.

    python scripts/make_requirements.py
"""
from importlib.metadata import version

SERVE = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "fastapi", "uvicorn"]
EXTRA = ["scipy", "matplotlib"]  # only needed for the experiment scripts


def pins(names):
    return "\n".join(f"{n}=={version(n)}" for n in names) + "\n"


open("requirements-serve.txt", "w").write(pins(SERVE))
open("requirements.txt", "w").write(pins(SERVE + EXTRA))
print(pins(SERVE + EXTRA))
