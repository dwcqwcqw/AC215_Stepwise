#!/usr/bin/env bash
set -euo pipefail
project=stepwise-ac215-20261010
region=us-central1
gcloud builds submit "$1" --project="$project" --region="$region" --config=deploy/k8s/cloudbuild.yaml \
  --substitutions="_IMAGE=$2,_FILE=$3" --service-account="projects/$project/serviceAccounts/stepwise-build@$project.iam.gserviceaccount.com" \
  --gcs-source-staging-dir="gs://${project}_cloudbuild/source" --suppress-logs
