# Use the same Python minor version as the one you trained with (see models/metadata.json)
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim

# XGBoost needs the OpenMP runtime, which slim images do not include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY predict.py .
COPY models/ models/

ENV MODEL_DIR=/app/models
EXPOSE 8000
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]
