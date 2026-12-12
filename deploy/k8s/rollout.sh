#!/usr/bin/env bash
# Pin by digest, wait for readiness, then verify a real model response inside GKE.
set -euo pipefail
image=${1:?expected an Artifact Registry image digest}
[[ "$image" =~ ^us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms5@sha256:[0-9a-f]{64}$ ]]
k=(kubectl -n stepwise)
previous=$("${k[@]}" get deployment stepwise -o jsonpath='{.spec.template.spec.containers[0].image}')
rollback() {
  echo "Release failed. Restoring $previous" >&2
  "${k[@]}" set image deployment/stepwise "app=$previous"
  "${k[@]}" rollout status deployment/stepwise --timeout=15m
}
trap rollback ERR
"${k[@]}" set image deployment/stepwise "app=$image"
"${k[@]}" rollout status deployment/stepwise --timeout=15m
"${k[@]}" port-forward deployment/stepwise 18105:8080 >runtime/ms5/forward.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
curl -fsS --retry 15 --retry-connrefused --retry-delay 2 http://127.0.0.1:18105/api/ready >runtime/ms5/ready.json
python3 - <<'PY'
import json
from pathlib import Path
root = Path('runtime/ms5')
ready = json.loads((root / 'ready.json').read_text())
model = json.loads((root / 'calibration.json').read_text())
assert ready['milestone'] == 'MS5'
assert ready['scorer']['calibration'] == model['data_sha256'][:12]
PY
python3 -m scripts.verify --url http://127.0.0.1:18105 --score-only
trap - ERR
