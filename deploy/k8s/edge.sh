#!/usr/bin/env bash
# Stage a tagged IAM-only reverse proxy, with the old revision still serving users.
set -euo pipefail
project=stepwise-ac215-20261010
ip=$(kubectl -n stepwise get service stepwise -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
[[ $ip == 10.128.* ]]
gcloud run deploy stepwise-api --project="$project" --region=us-central1 \
  --image="us-central1-docker.pkg.dev/$project/stepwise/ms5-edge:v1" \
  --network=default --subnet=default --vpc-egress=private-ranges-only \
  --set-env-vars="STEPWISE_INTERNAL_IP=$ip" --port=8080 --cpu=1 --memory=512Mi \
  --timeout=300 --concurrency=20 --min-instances=0 --max-instances=2 \
  --tag=ms5-check --no-traffic --quiet
