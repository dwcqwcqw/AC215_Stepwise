#!/usr/bin/env bash
set -euo pipefail
k=(kubectl -n stepwise)
for replicas in 1 2 1; do
  date -u
  echo "kubectl -n stepwise scale deployment/stepwise --replicas=$replicas"
  "${k[@]}" scale deployment/stepwise --replicas="$replicas"
  "${k[@]}" rollout status deployment/stepwise --timeout=15m
  "${k[@]}" wait deployment/stepwise "--for=jsonpath={.status.readyReplicas}=$replicas" --timeout=5m
  "${k[@]}" get deployment stepwise
  "${k[@]}" get pods -l app=stepwise
done
