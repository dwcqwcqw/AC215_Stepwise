#!/usr/bin/env bash
# One-time setup by the project owner. No service account key is created.
set -euo pipefail
project=stepwise-ac215-20261010
export CLOUDSDK_CORE_PROJECT=$project
pool=stepwise-github
sa=stepwise-release@$project.iam.gserviceaccount.com
gcloud iam service-accounts describe "$sa" >/dev/null 2>&1 || gcloud iam service-accounts create stepwise-release
gcloud iam workload-identity-pools describe "$pool" --location global >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools create "$pool" --location global
provider=(--workload-identity-pool "$pool" --location global)
gcloud iam workload-identity-pools providers describe actions "${provider[@]}" >/dev/null 2>&1 ||
  gcloud iam workload-identity-pools providers create-oidc actions "${provider[@]}" \
    --issuer-uri=https://token.actions.githubusercontent.com \
    --attribute-mapping='google.subject=assertion.sub,attribute.repository_id=assertion.repository_id' \
    --attribute-condition="assertion.repository_id=='1390902738' && assertion.repository_owner_id=='170075772' && assertion.ref=='refs/heads/main' && assertion.event_name=='push' && assertion.workflow_ref=='dwcqwcqw/AC215_Stepwise/.github/workflows/ms5.yml@refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding "$sa" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/238092527041/locations/global/workloadIdentityPools/$pool/attribute.repository_id/1390902738" >/dev/null
gcloud artifacts repositories add-iam-policy-binding stepwise --location=us-central1 --member="serviceAccount:$sa" --role=roles/artifactregistry.writer >/dev/null
gcloud projects add-iam-policy-binding "$project" --member="serviceAccount:$sa" --role=roles/container.clusterViewer --condition=None >/dev/null
gcloud iam service-accounts add-iam-policy-binding "stepwise-runtime@$project.iam.gserviceaccount.com" \
  --role=roles/iam.workloadIdentityUser --member="serviceAccount:$project.svc.id.goog[stepwise/scorer]" >/dev/null
