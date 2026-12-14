FROM python:3.14.3-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
# libgomp1 is the OpenMP runtime that XGBoost needs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src/ src/

# Data and the trained model stay outside the image. Mount the model at /app/artifacts (the default is
# /app/artifacts/model.joblib) or set MODEL_PATH; pass --input/--output arguments or the BATCH_INPUT /
# BATCH_OUTPUT environment variables, as a Cloud Run Job would.
ENTRYPOINT ["python", "-m", "src.predict"]
