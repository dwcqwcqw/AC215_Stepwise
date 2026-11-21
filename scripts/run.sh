#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runtime/artifacts runtime/data runtime/model-cache runtime/qdrant
docker compose version >/dev/null
project=$(docker compose config --format json | python3 -c \
  'import json,sys; print(json.load(sys.stdin)["services"]["api"]["environment"]["GOOGLE_CLOUD_PROJECT"])')
auth_dir=$(docker compose config --format json | python3 -c \
  'import json,sys; print(next(v["source"] for v in json.load(sys.stdin)["services"]["api"]["volumes"] if v["target"] == "/run/stepwise-auth"))')
mkdir -p "$auth_dir"
if [ -n "$project" ]; then
  python3 scripts/cloud-auth.py start "$auth_dir"
else
  echo "Set GOOGLE_CLOUD_PROJECT and sign in with gcloud to enable Gemini feedback and reference essays."
fi

# The pipeline jobs are expected to exit successfully. The web dependency chain
# gates startup on those jobs and API readiness, so wait for web health.
if ! docker compose up --build -d --wait --wait-timeout 1800 web; then
  docker compose ps -a
  echo "Startup failed. Run make logs or docker compose logs api."
  exit 1
fi
echo "Stepwise is ready: http://localhost:${STEPWISE_WEB_PORT:-8080} | API: http://localhost:${STEPWISE_API_PORT:-8000}/docs"
