# MS3 training, integration and deployment

## Execution status

**Completed.** Formal pipeline `stepwise-ms3-formal-20261031-f-subset` and child
`8848872406429728768` both returned SUCCEEDED in us-central1.
[W&B run trskirwz](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/trskirwz)
is Finished. The score-covered 2,048-example sample completed one epoch and all 256 recorded
steps on one A100; the FP16 scaler skipped six initial optimizer updates (250 scheduler advances).

[The public research scorer](https://stepwise-one.vercel.app/research.html) serves the completed
adapter through Cloud Run revision `stepwise-api-00063-hay`. Real public predictions,
422 input checks, 359-point readiness, request-log correlation and an eight-example CPU/GPU
serving check passed. The Cloud Run service retains private IAM and the established Vercel gateway.

**The fine-tune did not improve held-out agreement.** MAE is 1.986 versus 1.577 unadapted,
1.423 Gemini/RAG and 1.465 for a constant training median; all methods produced 96 valid outputs.
LR/GRA were each constant at 4 in this test. It remains a research demo; Gemini remains the
main feedback flow. [Full report](../docs/ms3/report.md), [comparison](../docs/ms3/comparison.json),
[deployment evidence](../docs/ms3/release-receipt.json), [public checks](../docs/ms3/public-verification.json)
and [11-slide English presentation](../docs/ms3/slides/Stepwise_MS3_Presentation.pptx).

[Execution history](../docs/ms3/execution-state.md) retains prior failed/cancelled attempts and
engineering pilots. [Cost estimate](../docs/ms3/cost-planning.json): USD22.83 including a USD10
reserve, using conservative resource rates; not a final invoice. The authorized limit was USD50.

## Changes from MS2

MS2 supplies the official-rubric retrieval, Gemini draft feedback and target essay generation.
MS3 adds a separate Qwen research scorer. Generated target essays retain the existing
write-once, qualitative-commentary policy. The new model does not replace that workflow.

| Component | MS3 implementation |
| --- | --- |
| Data preparation | `data.py`, `subset.py`: schema checks, deduplication, family grouping, frozen splits, quarantine and score-band-covered training sampling |
| Training | `train.py`: text-only Qwen3.5-0.8B with LoRA, W&B, validation and before/after evaluation |
| Memory use | `completion_loss.py`, `loss_check.py`: selected-position completion loss and verified checkpointed/accumulated gradients |
| Cloud workflow | `pipeline.py`, `launch_pipeline.py`, `job.py`: a Vertex Pipeline task runs verified preparation, training, evaluation and private artifact upload |
| Serving | `../shared/research_scorer.py`, `serve_worker.py`: isolated CPU model process behind FastAPI |
| Release | `release.py`: completed-artifact validation, a private preview, real inference, unchanged IAM and guarded traffic switching |
| API/UI | `POST /api/research-score`, `/research.html`, original demonstration fixture and request-ID forwarding |
| Monitoring/evaluation | `monitor.py`, `compare.py`, request completion logs and paired test-ID/reference checks |

The 359-point official RAG collection remains separate from the essay-training data.

## Data and model

The source is `chillies/ielts-writing-task2-essays`, revision
`fa42fa7a2b02941e002cfbf5146c3176ba21f413`, pinned in `../data/ms3/sources.lock.json`.
Its parquet SHA-256 is `634370b1a7c306bf6154f7294fe0d74f4cc9099243175023da806e2e11614128`.
Of 8,049 records, seven normalized duplicates and one confirmed training question/essay
mismatch leave 8,041 records: 5,604/1,241/1,196 in training/validation/test. Whole-group
allocation targets 80/10/10 of groups; unequal group sizes produce different record proportions.
The current user-directed formal plan selects 2,048 training rows, 128 validation rows and 96 test IDs deterministically. Every observed band in each criterion is covered by at least min(8, available) training rows; the remaining sample follows proportional half-band mean-label strata. [Coverage audit](../docs/ms3/training-subset-coverage.json). The original full-data plan is retained in config.json; use config-subset.json for the current formal run.

The publisher declares CC BY 4.0 and identifies Writing9 as upstream. This does not independently
verify upstream reuse rights or examiner provenance. Raw essays and prediction-level evidence
stay in private runtime/project storage. The larger unspecified-license Writing9 collection is
excluded. [Data review](../docs/ms3/data-review.md) includes source attribution and limitations.

`Qwen/Qwen3.5-0.8B` is pinned at `2fc06364715b967f1860aea9cf38778875588b17`.
The user selected the latest small Qwen candidate within a USD 50 incremental budget.
LoRA targets `q_proj`/`v_proj`, rank 8, alpha 16, dropout 0.05, with 319,488 trainable
parameters. One epoch, learning rate 0.0002 and seed 215 remain fixed. Hardware batch 4
with accumulation 2 gives effective batch 8. Training uses FP16 and non-reentrant activation
checkpointing, with KV caches disabled during training. Activation checkpointing recomputes
intermediates to save GPU memory. Separately, recovery checkpoints save the adapter,
optimizer, scheduler, RNG, trainer state and FP16 scaler every 64 recorded steps. Each is
uploaded create-only under a unique `recovery/checkpoint-N` prefix, with a final SHA-256
manifest marking completeness. Recovery requires the same immutable image, model/data
fingerprints, precision and training plan. It needs no additional IAM permissions.

The prototype context cap is 1,536 tokens. Overlength training/validation records are counted
and excluded, and test context failures remain failures. Nothing is silently truncated. The
pinned-tokenizer audit finds all selected formal records within the cap; the longest training prompt plus 64 output-token reserve is 886 tokens. Actual used counts must still be checked against the completed receipt.

## Existing cloud resources and access

Project: `stepwise-ac215-20261010`, number `238092527041`.
Training: earlier attempts `us-east1`/`us-west1`, formal A100 run `us-central1`; builds, artifacts and serving: `us-central1`; log bucket: `us-east4`.

The existing `stepwise-runtime` account has the pre-existing training/Gemini role. The user
approved only these additional resource bindings:

- `roles/storage.objectCreator` and custom `stepwiseMs3PipelineRead` on the dedicated
  `gs://stepwise-ms3-output-238092527041` bucket. The custom role contains only
  `storage.buckets.get` and `storage.objects.get`.
- `roles/secretmanager.secretAccessor` on `stepwise-ms3-wandb` only.
- Custom `stepwiseMs3PipelineSelfActAs`, containing only `iam.serviceAccounts.actAs`, for
  the runtime principal on its own service-account resource.

Role definitions are committed as `pipeline-read-role.yaml` and `pipeline-actas-role.yaml`.
There is no runtime object-delete permission. Attempt folders are unique and uploads are
create-only. The W&B key is read from Secret Manager at runtime; no key value belongs in Git,
Docker build arguments, reports, screenshots or chat.

The existing build account/staging bucket and Vercel federation remain in use. The existing
provider permits this Vercel project's preview and production subjects; no federation or
Cloud Run invoker policy expansion is part of MS3.

## Run the Vertex workflow

Use an authorized Cloud Shell session in the repository root. Confirm the remaining budget
and available single-GPU quota before starting another paid experiment. Reuse the same
run ID after an uncertain submission; choose a new ID only for an intentional new experiment.
Do not launch a standalone job in parallel with the pipeline.

Recovery image build `4ebd811a-b95a-4ae7-baa0-3519b6105bd0` succeeded from trainer
source `5180d43603570fc12251adfc322d8d684509dea7`. The Linux build passed tokenizer,
loss/gradient and checkpoint/resume equivalence checks. Use its verified digest:

```bash
MS3_TRAIN_IMAGE=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:5faef7e28cf12f6040d5cc5568b687e0fc96a0c01ec755effe286d0b1794f40d
python3 -m ms3.launch_pipeline \
  --run stepwise-ms3-reproduce-1 --image "$MS3_TRAIN_IMAGE" \
  --config ms3/config-subset.json --batch-size 4 --strategy SPOT --region us-central1 \
  --machine-type a2-highgpu-1g --accelerator-type NVIDIA_TESLA_A100 --hours 1.5 --max-pending-seconds 1800
```

The launcher uses the existing gcloud identity and committed `ms3/pipeline.json`. The training
container downloads and verifies the source, prepares splits and checks their fingerprints,
loads the pinned Qwen checkpoint, logs W&B metrics, evaluates the same test IDs before/after
training and uploads artifacts. A completed attempt contains `result/receipt.json`,
`result/learning-curves.json`, prediction/metric files and `result/adapter/`.

The current formal retry has a 90-minute running timeout; automatic job retries remain disabled.
The launcher supports STANDARD and SPOT, and a separate pending
supervisor cancels a job that remains queued beyond 30 minutes. `max_wait_duration`
is a FLEX_START setting and is not used as a Spot queue limit.

To rebuild after code changes, submit `ms3/cloudbuild.yaml` (or `cloudbuild-patch.yaml` for the
pinned-parent patch image), with `_IMAGE` pointing to this project's Artifact Registry path.
The full-image build uses the existing build account and staging bucket:

```bash
gcloud builds submit . --project=stepwise-ac215-20261010 --region=us-central1 \
  --config=ms3/cloudbuild.yaml \
  --substitutions=_IMAGE=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training:reproduce-1 \
  --service-account=projects/stepwise-ac215-20261010/serviceAccounts/stepwise-build@stepwise-ac215-20261010.iam.gserviceaccount.com \
  --gcs-source-staging-dir=gs://stepwise-ac215-20261010_cloudbuild/source
```

Resolve the successful build's immutable image digest before pipeline submission. The build
runs `ms3.smoke` with the pinned tokenizer and numerical loss/all-gradient checks on Linux.

To change/recompile the DAG, install `ms3/pipeline-requirements.txt` in an isolated environment
and run `python -m ms3.pipeline --output ms3/pipeline.json`. The checked-in workflow has one
`CustomTrainingJobOp`; preparation and both evaluations run inside that task's container.

```bash
python3 -m ms3.monitor --pipeline stepwise-ms3-formal-20261031-f-subset --region us-central1
```

This records actual pipeline/child states and queries the regional log view. JSON quoting
prevents training progress bars' terminal controls from overwriting diagnostic output.

## Compare the frozen sample

The existing `gemini-baseline-metrics.json` includes 96 valid records after one retained
transport-only retry for 31 initial failures. The first-pass receipt is preserved. Macro
criterion MAE is 1.423177 against third-party labels. The training-median reference is 1.464844.
These are label-agreement measurements, not examiner accuracy.

Once actual formal prediction files are downloaded to ignored runtime storage:

```bash
python3 -m ms3.compare \
  --test runtime/ms3/formal-data/test.jsonl \
  --qwen runtime/ms3/formal-result \
  --gemini runtime/ms3/gemini-baseline/gemini-rag-predictions.json \
  --output docs/ms3/comparison.json
```

The comparison refuses dropped/duplicated IDs or changed labels. It retains failed outputs
in completion/all-record agreement. It also reports equal-family summaries because 68 of
96 test essays belong to one of the 12 represented families. Token loss is not a scoring
accuracy percentage. Gemini full-feedback latency and Qwen generation latency measure different work.

## Deploy the completed model

The CPU serving base is already built and pinned at
`us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-serving-base@sha256:15f9528d0896e11b65effbe483a2e1fbafec5a6e2854e9a6f610c66b81c1fb34`.
`cloudbuild-serving-base.yaml` rebuilds its `model-base` stage without requiring an adapter.
It preserves the established API environment and creates `/opt/ms3-env` for the incompatible
Transformers 5 / Hugging Face Hub dependencies. The model worker uses private stdin/stdout
pipes and opens no network listener.

After the formal pipeline and its child are both SUCCEEDED, use the exact completed attempt URI
and inspect the currently serving revision before running:

```bash
python3 -m ms3.release \
  --pipeline stepwise-ms3-reproduce-1 --training-region us-central1 \
  --artifact-uri '<completed gs://.../training/attempt-... URI>' \
  --training-image "$MS3_TRAIN_IMAGE" \
  --expected-live-revision stepwise-api-00063-hay
```

The script verifies the completed receipt and frozen 96-record test, copies only the adapter
and receipt into a serving image, builds it, and deploys a private no-traffic preview. It checks
rubric readiness, actual original-example prediction, model/run identity and request ID. It
compares service IAM and traffic before promotion, and restores previous traffic if the final
canonical readiness check fails. A reviewed inactive preview can be retried with
`--expected-ready-revision`; this is separate from the expected live traffic revision.

Serving uses 4 vCPU, 8 GiB, one concurrent request, zero minimum instances and one maximum
instance per revision. The new service retains existing Gemini/RAG configuration and private IAM.

The frontend uses the existing Vercel `stepwise` project. After backend verification:

```bash
npx vercel@65.9.0 deploy --prod --yes --scope baileys-projects-7e3a3dc4
```

The frontend build excludes all `data/`, `runtime/`, model environments and credentials. Only
an original public demonstration fixture is packaged with frontend assets. See
[frontend build notes](../docs/ms3/frontend-build.md).

## API, logs and tests

The verified fixed entry is [the public research scorer](https://stepwise-one.vercel.app/research.html). [Real public responses](../docs/ms3/public-verification.json) and [the matching curl/log pair](../docs/ms3/curl-verification.json) record actual inference.
The same-origin prediction endpoint is `POST /api/research-score`.
[API contract and log commands](../docs/ms3/api.md) document fields, errors and request IDs.

The new request event logs route, status, completion and elapsed time without essay content,
query strings or authorization headers. The log view is
`projects/stepwise-ac215-20261010/locations/us-east4/buckets/_Default/views/_AllLogs`.
HTTP success alone does not identify every semantic error in legacy streaming responses.

```bash
uv sync --project services/api --frozen --group dev
services/api/.venv/bin/python -m pytest -q
npm ci --ignore-scripts
npm test
npm audit
```

API and scorer environments remain isolated. The Linux image smoke check separately verifies
the numerical objective with Torch/Transformers. [Test results](../docs/ms3/test-results.json)
are distinct from actual GPU execution and deployed-model evidence. The user-authorized
incremental budget is USD 50; runtime bounds are not an account-wide billing cutoff. Reported
Gemini token usage has a nominal value of USD 5.59, not a final bill. See the execution record
for all retained failed attempts and resource scope.

The team presentation must use actual results and screenshots. [TF preparation](../docs/ms3/tf-prep.md)
explains the code and proposed work areas, including implementation assistance. Every member
should understand the complete system. Submit the final full `milestone3` commit hash on
Canvas; this workflow does not submit it or send messages to the TF.


For an actual post-deployment contract check, run:

```bash
python3 -m ms3.verify_deployment --training-run-id ACTUAL_COMPLETED_RUN_ID \
  --output runtime/ms3/public-verification.json
```

This performs one original demonstration prediction, checks missing/blank/over-context
input rejections, checks rubric readiness before and after, and records response request IDs.
It uses normal HTTPS verification and does not read or persist an authentication key.


To resume an interrupted attempt, first verify that its pipeline and child are terminal,
then select an uploaded `recovery/checkpoint-N/manifest.json` using the authorized operator
identity. Submit a new run ID with the same image and training arguments plus
`--resume-uri gs://stepwise-ms3-output-238092527041/PREVIOUS_RUN/training/attempt-UUID/recovery/checkpoint-N`.
The runtime reads only the explicit manifest and its declared, hash-verified files. It never
lists bucket objects. `Trainer.train(resume_from_checkpoint=...)` restores the adapter,
optimizer, scheduler, RNG and scaler and skips already-trained batches. No frozen test-set
results are used to choose hyperparameters. For a west-region release, pass
`--training-region us-west1` to `ms3.release`; serving remains in `us-central1`.

A tiny hybrid-attention Qwen LoRA check compares uninterrupted training with interruption
and resume, including nonzero dropout, optimizer moments and scheduler state. It runs
inside `ms3.smoke`, alongside the existing numerical loss/gradient checks. CPU equivalence
is separate from actual cloud checkpoint publication and any subsequent GPU resume.

When resuming, Hugging Face's aggregate `train_runtime` describes only the continuation,
and aggregate loss/speed metrics can use planned/global denominators. The receipt marks
this scope explicitly. Use the restored per-step history for the loss curve and the complete
resource ledger for costs; do not treat a continuation's summary as the whole epoch.
A completed receipt also requires the planned global step and epoch to be reached.

## Reproduce the report figures

After collecting the completed formal receipt, actual Trainer history and paired comparison into
`docs/ms3/qwen-formal-receipt.json`, `learning-curves.json` and `comparison.json`, install
`ms3/analysis-requirements.txt` in a separate analysis environment and run:

```bash
python -m ms3.plot_results
```

This exports PNG and SVG figures from actual values, without synthetic loss points or omitted
comparison methods. The charts show third-party label agreement, not examiner accuracy.
