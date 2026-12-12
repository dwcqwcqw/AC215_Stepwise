# Reuse the verified CPU scorer, encoder, tokenizer and offline ONNX cache by digest.
FROM us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-matched-serving@sha256:aae8f3c566e86e0a5bf7e63dce13238b5ef9ca3a3175a6f6a72dc81e3ae43e1f
WORKDIR /app
COPY services/api/pyproject.toml services/api/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY shared /app/shared
COPY services/api /app/services/api
COPY ms3 /app/ms3
COPY data/sources.lock.json /app/data/
COPY processed /data/processed
COPY public /app/public
COPY calibration.json checksum /app/
ENV STEPWISE_CALIBRATION=/app/calibration.json STEPWISE_STATIC=/app/public
RUN python -c "import json; from shared.calibration import validate; validate(json.load(open('calibration.json')))"
CMD ["/bin/sh","-ec","export STEPWISE_CALIBRATION_SHA256=$(cat /app/checksum); exec uvicorn services.api.main:app --host 0.0.0.0 --port 8080"]
