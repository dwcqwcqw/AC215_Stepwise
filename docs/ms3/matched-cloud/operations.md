# Stepwise MS3 operations

## Train on Vertex AI

Run these commands from the repository root in authorized Google Cloud Shell. The Stepwise project needs Vertex AI, Artifact Registry, Cloud Build and Cloud Storage enabled. The existing build service account can publish images. The runtime service account can write to the designated results bucket and read the W&B secret version named by the launcher. The training image loads the pinned Writing9 snapshot and ModernBERT base revision. It verifies split hashes and sends epoch metrics and selected checkpoint metadata to W&B. Store the W&B API key in Secret Manager and give access to the runtime account. The key does not belong in Git or shell history. [Launcher](../../../ms3/launch_matched.py) · [W&B setup in the training entry point](../../../ms3/matched_cloud_job.py).

```sh
PROJECT=stepwise-ac215-20261010
REGION=us-central1
BUILD_ACCOUNT="projects/${PROJECT}/serviceAccounts/stepwise-build@${PROJECT}.iam.gserviceaccount.com"
STAGE="gs://${PROJECT}_cloudbuild/source"
TRAIN_REPO="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched"
TRAIN_BUILD=$(gcloud builds submit . --async --project "$PROJECT" --region "$REGION" \\
  --config ms3/cloudbuild-matched.yaml --substitutions "_IMAGE=${TRAIN_REPO}:$(git rev-parse --short HEAD)" \\
  --service-account "$BUILD_ACCOUNT" --gcs-source-staging-dir "$STAGE" --format='value(id)')
gcloud builds describe "$TRAIN_BUILD" --project "$PROJECT" --region "$REGION" \\
  --format='value(status,results.images[0].digest)'
```

Wait for the build status to be `SUCCESS`, then resolve its digest and submit one Custom Job. Give each intentional run a unique name. The command below uses the launcher mode for an operator-authorized run.

```sh
TRAIN_DIGEST=$(gcloud builds describe "$TRAIN_BUILD" --project "$PROJECT" --region "$REGION" \\
  --format='value(results.images[0].digest)')
RUN="stepwise-ms3-matched-repro-$(date -u +%Y%m%d%H%M)"
python3 -m ms3.launch_matched --name "$RUN" --image "${TRAIN_REPO}@${TRAIN_DIGEST}" \\
  --without-spend-cap --submit
gcloud ai custom-jobs list --project "$PROJECT" --region "$REGION" --filter="displayName=$RUN"
```

The job uses one T4 GPU, one worker, a 60-minute timeout, and no automatic retries. Training results go to `gs://stepwise-ms3-output-238092527041/<run>/attempt-<id>/`. Check job status in Vertex AI and compare its W&B run with the registered metrics. Use the separate evaluation steps after freezing the checkpoint. [Training run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [Training configuration, split reconstruction and blind evaluation](README.md) · [Automated Qwen Vertex Pipeline](../../../README.md#automated-vertex-ai-pipeline).

## Redeploy the verified scorer

The API runs on Cloud Run service `stepwise-api` in `us-central1`. The release verifier deploys a tagged private preview with 4 vCPUs, 8 GiB memory, concurrency 1, a 300-second request timeout, and an instance range of 0–1. Vercel's same-origin gateway uses its federated service identity to invoke Cloud Run. An authorized operator can recreate a preview of the recorded release using the original immutable build. [Cloud Run release receipt](serving-release.json) · [Release verifier](../../../ms3/verify_moe_release.py) · [Gateway](../../../api/gateway.mjs).

```sh
SERVE_BUILD=0cfcd96e-50bb-41d8-aa10-5c3fa05a2f61
SERVE_IMAGE=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-matched-serving:moe-redeploy
python3 -m ms3.verify_moe_release preview "$SERVE_BUILD" "$SERVE_IMAGE"
# After the private preview prints PREVIEW PASSED, promote and retest the public API.
python3 -m ms3.verify_moe_release promote
```

The commands above reproduce the earlier MoE release and do not include later UI or range logic. The current range-enabled API is `stepwise-api-range-8914089`; build its patch with `ms3/cloudbuild-moe-flow-patch.yaml` using the immutable MoE serving base, deploy a no-traffic preview and verify the range flow before promotion.

The earlier verifier resolves the build's immutable image digest and checks the official rubric index, checkpoint SHA-256, original scores, Gemini feedback, revised essay, and target-blind rescoring. Promotion verifies the public flow and rolls back to the prior revision if it fails.

To rebuild from repository sources, stage the exact evaluated artifact and model card assets in the repository root. Download the model from the pinned Hugging Face release or copy the same checkpoint from the completed private Vertex attempt. The following download requires the Hugging Face CLI and Python 3.12.

```sh
MODEL_DIR=.ms3-matched-serving-model
mkdir -p "$MODEL_DIR/modernbert-tokenizer"
hf download Baileyy/stepwise-ielts-modernbert-moe \\
  --revision a717d7902963f5f6a38a724e2decd629f7181b23 \\
  model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json \\
  --local-dir "$MODEL_DIR"
mv "$MODEL_DIR/config.json" "$MODEL_DIR/tokenizer.json" "$MODEL_DIR/tokenizer_config.json" \\
  "$MODEL_DIR/special_tokens_map.json" "$MODEL_DIR/modernbert-tokenizer/"
cp docs/ms3/matched-cloud/moe-4096-training-receipt.json "$MODEL_DIR/receipt.json"
cp docs/ms3/matched-cloud/final-matched-comparison.json "$MODEL_DIR/quality-comparison.json"
python3 -c 'from pathlib import Path; from ms3.matched_release import write_manifest; print(write_manifest(Path(".ms3-matched-serving-model")))'

PROJECT=stepwise-ac215-20261010
REGION=us-central1
SERVE_IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched-serving:$(git rev-parse --short HEAD)"
SERVE_BUILD=$(gcloud builds submit . --async --project "$PROJECT" --region "$REGION" \\
  --config ms3/cloudbuild-matched-serving.yaml --substitutions "_FORMAT=modernbert-moe-v1,_IMAGE=$SERVE_IMAGE" \\
  --service-account "projects/${PROJECT}/serviceAccounts/stepwise-build@${PROJECT}.iam.gserviceaccount.com" \\
  --gcs-source-staging-dir "gs://${PROJECT}_cloudbuild/source" --format='value(id)')
python3 -m ms3.verify_moe_release preview "$SERVE_BUILD" "$SERVE_IMAGE"
```

The manifest and image build reject a checkpoint whose SHA-256 differs from the evaluated release. After a successful preview, use the same promotion command as above. Keep staged weights outside Git.

## Product API examples

Numeric scoring and readiness use JSON. The feedback and reference routes use NDJSON with `type: progress` events followed by `type: result` or `type: error`. Scores are keyed by TR, CC, LR and GRA. A streamed result returns the model provenance alongside feedback or the independently scored reference draft.

```sh
BASE=https://stepwise-one.vercel.app
curl --fail-with-body "$BASE/api/ready"
curl --fail-with-body -N "$BASE/api/feedback/stream" \\
  -H 'Content-Type: application/json' --data-binary @data/ms3/demo-request.json
jq '{prompt, source_essay: .essay, target_band: 7, target_range: "6.5-7.5"}' data/ms3/demo-request.json | \\
  curl --fail-with-body -N "$BASE/api/model-essay/stream" \\
    -H 'Content-Type: application/json' --data-binary @-
```

`target_range` accepts `5.5-6.5`, `6.5-7.5` or `7.5+`. Send the corresponding representative `target_band` (6.0, 7.0 or 8.0). MoE receives only question and essay. The `revision_history` and final scoring fields let an integration verify the returned draft and scores together. If the independent overall estimate remains outside the range after one revision, the stream ends with an error and asks the user to retry. The legacy single-band request is retained for older clients. [Request and response implementation](../../../services/api/main.py) · [Monitoring and request ID lookup](../../../README.md#production-monitoring).
