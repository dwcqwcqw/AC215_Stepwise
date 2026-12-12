#!/usr/bin/env bash
set -euo pipefail
for service in ingest chunk index api web; do
  echo "Unit test in $service"
  docker compose run --no-deps --rm -T "$service" python - "$service" <tests/containers/check.py
done
curl --fail --silent --show-error http://127.0.0.1:8000/ready >/dev/null
curl --fail --silent --show-error http://127.0.0.1:8080/api/ready >/dev/null
