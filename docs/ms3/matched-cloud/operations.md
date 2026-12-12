# Stepwise MS3 operations

## Train on Vertex AI

Run these commands from the repository root in authorized Google Cloud Shell. The Stepwise project needs Vertex AI, Artifact Registry, Cloud Build and Cloud Storage enabled. The existing build service account can publish images. The runtime service account can write to the designated results bucket and read the W&B secret version named by the launcher. The training image loads the pinned Writing9 snapshot and ModernBERT base revision. It verifies split hashes and sends epoch metrics and selected checkpoint metadata to W&B. Store the W&B API key in Secret Manager and give access to the runtime account. The key does not belong in Git or shell history. [Launcher](../../../ms3/launch_matched.py) · [W&B setup in the training entry point](../../../ms3/matched_cloud_job.py).

```sh
PROJECT=stepwise-ac215-20261010
REGION=us-central1
BUILD_ACCOUNT="projects/${PROJECT}/serviceAccounts/stepwise-build@${PROJECT}.iam.gserviceaccount.com"
STAGE="gs://${PROJECT}_cloudbuild/source"
TRAIN_REPO="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched"
TRAIN_BUILD=$(gcloud builds submit . --async --project "$PROJECT" --region "$REGION" \
  --config ms3/cloudbuild-matched.yaml --substitutions "_IMAGE=${TRAIN_REPO}:$(git rev-parse --short HEAD)" \
  --service-account "$BUILD_ACCOUNT" --gcs-source-staging-dir "$STAGE" --format='value(id)')
gcloud builds describe "$TRAIN_BUILD" --project "$PROJECT" --region "$REGION" \
  --format='value(status,results.images[0].digest)'
```

Wait for the build status to be `SUCCESS`, then resolve its digest and submit one Custom Job. Give each intentional run a unique name. The command below uses the launcher mode for an operator-authorized run.

```sh
TRAIN_DIGEST=$(gcloud builds describe "$TRAIN_BUILD" --project "$PROJECT" --region "$REGION" \
  --format='value(results.images[0].digest)')
RUN="stepwise-ms3-matched-repro-$(date -u +%Y%m%d%H%M)"
python3 -m ms3.launch_matched --name "$RUN" --image "${TRAIN_REPO}@${TRAIN_DIGEST}" \
  --without-spend-cap --submit
gcloud ai custom-jobs list --project "$PROJECT" --region "$REGION" --filter="displayName=$RUN"
```

The job uses one T4 GPU, one worker, a 60-minute timeout, and no automatic retries. Training results go to `gs://stepwise-ms3-output-238092527041/<run>/attempt-<id>/`. Check job status in Vertex AI and compare its W&B run with the registered metrics. Use the separate evaluation steps after freezing the checkpoint. [Training run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [Training configuration, split reconstruction and blind evaluation](README.md) · [Automated Qwen Vertex Pipeline](../../../README.md#automated-vertex-ai-pipeline).

## Redeploy the current range-enabled product

These commands rebuild the current API flow on top of the immutable, evaluated MoE serving image. Run from the repository root in an authenticated Cloud Shell with access to Cloud Build, Artifact Registry and Cloud Run. The existing `stepwise-api` service supplies its runtime identity, secrets, environment, memory, concurrency, timeout and private IAM. Inspect those settings and traffic before deploying; do not alter IAM or overwrite another operator's traffic changes. The backend rollout and the Vercel frontend are separate.

### 1. Record the active revision and build the API patch

```sh
PROJECT=stepwise-ac215-20261010
REGION=us-central1
SERVICE=stepwise-api
REPO="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched-serving"
BASE_IMAGE="${REPO}@sha256:0f2af53467ba82e0c8061879ea929427beb3dc2f267d4d2fbf36e7ea83446188"
SUFFIX="ms3-$(date -u +%Y%m%d%H%M%S)"
IMAGE="${REPO}:${SUFFIX}"

# This procedure expects one revision to have all production traffic.
gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format=json > /tmp/stepwise-before.json
LIVE_REV=$(jq -r '[.status.traffic[] | select(.percent == 100) | .revisionName] | if length == 1 then .[0] else empty end' /tmp/stepwise-before.json)
test -n "$LIVE_REV" || { echo 'Record and review the existing traffic split first.'; exit 1; }
printf 'Current production revision: %s\n' "$LIVE_REV"
gcloud run revisions describe "$LIVE_REV" --project "$PROJECT" --region "$REGION" --format=json > /tmp/stepwise-live-revision.json

BUILD=$(gcloud builds submit . --async --project "$PROJECT" --region "$REGION" \
  --config ms3/cloudbuild-moe-flow-patch.yaml \
  --substitutions "_BASE_IMAGE=${BASE_IMAGE},_IMAGE=${IMAGE}" \
  --service-account "projects/${PROJECT}/serviceAccounts/stepwise-build@${PROJECT}.iam.gserviceaccount.com" \
  --gcs-source-staging-dir "gs://${PROJECT}_cloudbuild/source" --format='value(id)')
gcloud builds describe "$BUILD" --project "$PROJECT" --region "$REGION" \
  --format='value(status,results.images[0].digest)'
```

Wait for `SUCCESS` before continuing. Stop on any other terminal status. Capture the completed digest rather than relying on the mutable image tag.

```sh
DIGEST=$(gcloud builds describe "$BUILD" --project "$PROJECT" --region "$REGION" --format='value(results.images[0].digest)')
test -n "$DIGEST" || { echo 'Build digest is unavailable.'; exit 1; }
gcloud run deploy "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --image "${REPO}@${DIGEST}" --no-traffic --tag ms3-preview \
  --revision-suffix "$SUFFIX" --quiet
CANDIDATE="${SERVICE}-${SUFFIX}"
PREVIEW_URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format=json | jq -r '.status.traffic[] | select(.tag == "ms3-preview") | .url')
test -n "$PREVIEW_URL" && test "$PREVIEW_URL" != null || { echo 'Preview URL is unavailable.'; exit 1; }
printf 'Candidate: %s\nPreview URL: %s\n' "$CANDIDATE" "$PREVIEW_URL"
```

### 2. Verify the private preview before promotion

The caller needs the existing Cloud Run invoker role. The identity token is passed at runtime; do not save it to the repository or print it. The demo essay is a repository fixture. Confirm `ready` reports `modernbert-moe-v1`, `target_blind: true`, and 359 rubric points. Confirm scoring returns four scores and the expected run ID.

```sh
curl --fail-with-body --show-error --max-time 120 \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" "$PREVIEW_URL/ready" | jq '{status, scorer, points}'
curl --fail-with-body --show-error --max-time 120 \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" -H 'Content-Type: application/json' \
  --data-binary @data/ms3/demo-request.json "$PREVIEW_URL/api/research-score" | \
  jq '{mode, scores, target_blind, training_run_id, checkpoint_sha256}'
```

Then verify a real reference generation. A successful result must include `within_target_range: true`, an estimated overall band within the selected inclusive range and independent checks in `revision_history`. A 503 or a terminal `type: error` means the preview has **not** passed; inspect the error and retry or fix the service before proceeding. A single successful generation does not establish success rates for every essay or band range.

```sh
jq '{prompt, source_essay: .essay, target_band: 7, target_range: "6.5-7.5"}' data/ms3/demo-request.json > /tmp/stepwise-model-request.json
curl --fail-with-body --show-error --max-time 300 \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" -H 'Content-Type: application/json' \
  --data-binary @/tmp/stepwise-model-request.json "$PREVIEW_URL/api/model-essay" > /tmp/stepwise-model-result.json
jq '{status, target_range, within_target_range, notice, revision_history}' /tmp/stepwise-model-result.json
jq -e '.target_range == "6.5-7.5" and .within_target_range == true and (.revision_history | length > 0) and ([.revision_history[].target_blind] | all)' /tmp/stepwise-model-result.json >/dev/null
```

Verify the feedback stream too. NDJSON `type: error` is a failure even if the HTTP status was 200. The final event must be a result with four criterion cards, scores and rubric evidence.

```sh
curl --fail-with-body --show-error -N --max-time 300 \
  -H "Authorization: Bearer $(gcloud auth print-identity-token)" -H 'Content-Type: application/json' \
  --data-binary @data/ms3/demo-request.json "$PREVIEW_URL/api/feedback/stream" > /tmp/stepwise-feedback.ndjson
jq -s -e 'last | .type == "result" and (.result.criteria | length == 4) and (.result.scoring.scores | keys | sort == ["CC", "GRA", "LR", "TR"])' /tmp/stepwise-feedback.ndjson >/dev/null
jq -s 'last | {type, scores: .result.scoring.scores, criteria: [.result.criteria[] | {name, score, rubric}]}' /tmp/stepwise-feedback.ndjson
```

Inspect the rubric evidence and the selected candidate's configuration, then check current traffic again. Stop if any check fails or if another operator has changed the service.

### 3. Promote and verify; roll back on failure

```sh
gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format=json | jq '.status.traffic'
gcloud run services update-traffic "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --to-revisions "${CANDIDATE}=100" --quiet
curl --fail-with-body --show-error --max-time 120 https://stepwise-one.vercel.app/api/ready | jq '{status, scorer, points}'
curl --fail-with-body --show-error --max-time 120 https://stepwise-one.vercel.app/api/research-score \
  -H 'Content-Type: application/json' --data-binary @data/ms3/demo-request.json | jq '{mode, scores, training_run_id}'
```

If the public checks fail, restore the recorded production revision and investigate:

```sh
gcloud run services update-traffic "$SERVICE" --project "$PROJECT" --region "$REGION" \
  --to-revisions "${LIVE_REV}=100" --quiet
```

### 4. Deploy the matching frontend

From the repository linked to the existing Vercel `stepwise` project, build and run the frontend tests. Deploy a production candidate without assigning the production domain, verify the returned candidate URL and the four-step flow, then promote that exact candidate. `--skip-domain` is essential to avoid changing the public site before verification.

```sh
npm ci --ignore-scripts
npm test
npm run build
npx vercel deploy --prod --skip-domain --yes
# Copy the candidate URL printed by Vercel after the build succeeds.
CANDIDATE_URL='https://REPLACE-WITH-VERCEL-CANDIDATE.vercel.app'
npx vercel promote "$CANDIDATE_URL" --yes
```

After promotion, open [the production site](https://stepwise-one.vercel.app), check the target range choices and exercise the feedback and model-essay flows. Use Vercel's deployment history to restore the previous frontend if needed. [Backend release evidence](serving-release.json) · [Range verification](range-verification.json) · [Cloud Run and gateway configuration](../../../README.md#production-monitoring).

## Product API examples

Numeric scoring and readiness use JSON. The feedback and reference routes use NDJSON with `type: progress` events followed by `type: result` or `type: error`. Scores are keyed by TR, CC, LR and GRA. A streamed result returns the model provenance alongside feedback or the independently scored reference draft.

```sh
BASE=https://stepwise-one.vercel.app
curl --fail-with-body "$BASE/api/ready"
curl --fail-with-body -N "$BASE/api/feedback/stream" \
  -H 'Content-Type: application/json' --data-binary @data/ms3/demo-request.json
jq '{prompt, source_essay: .essay, target_band: 7, target_range: "6.5-7.5"}' data/ms3/demo-request.json | \
  curl --fail-with-body -N "$BASE/api/model-essay/stream" \
    -H 'Content-Type: application/json' --data-binary @-
```

`target_range` accepts `5.5-6.5`, `6.5-7.5` or `7.5+`. Send the corresponding representative `target_band` (6.0, 7.0 or 8.0). MoE receives only question and essay. The `revision_history` and final scoring fields let an integration verify the returned draft and scores together. If the independent overall estimate remains outside the range after one revision, the stream ends with an error and asks the user to retry. The legacy single-band request is retained for older clients. [Request and response implementation](../../../services/api/main.py) · [Monitoring and request ID lookup](../../../README.md#production-monitoring).
