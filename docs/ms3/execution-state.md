# MS3 execution state — in progress, 2026-10-31

The standalone GPU engineering pilot succeeded. Formal training, successful pipeline execution
and the new model deployment remain outstanding.

- Repository: https://github.com/dwcqwcqw/AC215_Stepwise, published branch `milestone3`.
- Base: `77f44704bbe8ba5ef0df4626d4168fc8364f3465` (`bei-li`).
- Budget: user-authorized incremental total at most USD 50.
- Model: Qwen/Qwen3.5-0.8B, immutable revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Formal data: 5,604 training, 1,241 validation, 1,196 test records. One manually confirmed
  prompt/essay mismatch is quarantined after original group assignment; test hash is unchanged.
- W&B and Secret Manager runtime integration are verified by the failed first engineering run.
- First immutable training image: `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:77427b61f0febd13e17b45573ef77dbb956c7b91e7d20bef6df193737d159013`.
- First Spot T4 job: `projects/238092527041/locations/us-east1/customJobs/5866161921668939776`.
  It loaded model weights but failed during initial prediction because the tokenizer returned
  a BatchEncoding dictionary and the code tried to read tensor `.shape` directly. Default
  platform retries also exposed an artifact overwrite error. This is not a successful run.
- Fix commit: `2256da5`: explicit dictionary tokenization and model keyword inputs, unique
  artifact attempt prefixes, create-only writes, and disabled automatic retries in the launcher.
- Patch image build: `2e5e9106-5ace-4bb6-b24b-7990e169ebad`, us-central1. Includes actual pinned
  tokenizer smoke check. The supervisor starts at most one 1,200-second Spot T4 pilot after SUCCESS.
- Second configured T4 job: `8665149090079703040`, W&B `eci0vrj1`. Actual run metadata
  showed CPU-only hardware and float32, with zero GPU-utilization samples. It was cancelled
  and the platform returned `JOB_STATE_CANCELLED`. No completed adapter is claimed.
- Current training image build: `b07960a5-5b05-455f-aaa0-769cc90cb7c3`, source `22cc9fe`.
  Training now refuses CPU fallback by default and records the actual Torch/CUDA/device identity.
  It also exports per-step learning curves and emits benchmark progress. Formal validation
  runs every 64 optimizer steps to avoid unnecessary repeated full validation passes.
- CUDA visibility fix: `e0a2e1c`, setting NVIDIA device/capability variables and driver-library
  paths in the image and submitted job definitions. This was verified by the third pilot: Tesla T4, Torch 2.6.0+cu124, CUDA 12.4. Cloud launcher and compiled pipeline SHA-256 match local files.
- Third limited pilot: `projects/238092527041/locations/us-east1/customJobs/5962989313657405440`.
  The platform returned `JOB_STATE_SUCCEEDED`. It trained 64 examples in 96.1748 seconds,
  evaluated eight records before/after adaptation and saved artifacts. W&B run `5kgcqkpu`. Supervisor log `/tmp/stepwise-ms3-pilot-c.log`
  and private receipts are under `/home/bel472/stepwise-ms3-deploy-20261031/runtime/ms3/` in Cloud Shell.
- The 96-record Gemini/RAG baseline is complete: 96 valid responses after one retained
  transport-only retry for 31 failures. First-pass results are separately preserved.
- The first Vertex pipeline attempt failed its pre-start permission check, specifically
  `storage.objects.get`; no GPU training child task was created by that attempt.
- Trained research API route and structured request logging are implemented and locally tested;
  deployment remains outstanding. The established Gemini/RAG flow remains the baseline.

## Resource scope

Project `stepwise-ac215-20261010`, project number `238092527041`. Existing runtime identity:
`stepwise-runtime@stepwise-ac215-20261010.iam.gserviceaccount.com`.
The user initially approved resource-scoped `roles/storage.objectCreator` on
`gs://stepwise-ms3-output-238092527041` and `roles/secretmanager.secretAccessor` on
`projects/238092527041/secrets/stepwise-ms3-wandb`. No credential values are stored in source.
After the observed pipeline error, the user separately approved these exact additions:
- `storage.buckets.get` and `storage.objects.get` on this dedicated MS3 bucket only,
  using custom role `stepwiseMs3PipelineRead`.
- `iam.serviceAccounts.actAs` for the runtime principal on its own service-account resource
  only, using custom role `stepwiseMs3PipelineSelfActAs`.

Role definitions are in `ms3/pipeline-read-role.yaml` and `ms3/pipeline-actas-role.yaml`.
No deletion, project-wide storage access or access to another service account is authorized.

Actual billed total has not been retrieved. Cost estimates must distinguish reported token
usage and bounded resource reservations from final billing. No Canvas submission or TF message
is authorized. Final evidence and slides must use actual successful executions and results.


## Validated optimization and next pipeline

- Optimized image source `fc84bad`, build `6a10142e-d34c-46a4-b99f-e4b155447e6f`, SUCCESS.
- Image: `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:81024664e3ee1b98998f5254839eb90b902484ea50cdbd304dea933812e7b709`.
- The build validates pinned tokenization and loss/gradient equivalence against complete Qwen
  vocabulary logits, including microbatch accumulation. The optimized loss calculates logits
  only at positions contributing to the completion objective.
- Pipeline validation submitted as `stepwise-ms3-throughput-pipeline-20261031-a`, with 64 training
  records, batch 4, accumulation 2, maximum-length padding and a 30-minute execution limit.
  Its log is `/tmp/stepwise-ms3-throughput-pipeline-a.log` in the original authorized Cloud Shell.
- CPU serving-base build `8d53e9d4-9f6c-4ef4-aff2-fba59b51d292` uses source `68cb5ab`.
  Its uploaded archive SHA-256 is `65a2920cb09b3f4e9a1d4a6bf9a9926cd5f7fca87631ab082f6fd269853fe020`.
- Full Python verification after the checkpoint correction: 194 passed.
- Pipeline `-b` launched actual T4 job `1810951932198518784` but failed at the first
  training step with CUDA out-of-memory at batch 4 and 1,536-token padding. W&B `gu5hz17h`.
- Pipeline `-c` launched T4 job `7712919243867553792`; batch 2 also failed the same
  maximum-length pressure test with CUDA out-of-memory. W&B `n91moj8c`.
- Next patch enables non-reentrant gradient checkpointing and disables unused training KV
  caches. The local full-loss/all-parameter-gradient check passes with checkpointing,
  and all 194 Python tests pass. Another GPU check is required before formal training.
- Serving-base build succeeded. Immutable image digest:
  `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-serving-base@sha256:15f9528d0896e11b65effbe483a2e1fbafec5a6e2854e9a6f610c66b81c1fb34`.
- The CLI identity already has log-read/view access. The project stores its log buckets in
  `us-east4`; querying that explicit view succeeds without a new permission grant.
  Actual Vertex training logs use resource type `ml_job`. `ms3/monitor.py` records both.

## Successful checkpointed workflow and formal run

- Source `078cc14`, build `743290fb-0a24-4c7e-80b4-dc335cfd5fa6`, SUCCESS.
- Training image: `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:28b953cab3c3047baae8fc85f9085b83c0eea7edd8d258940f69389a7ff0ff95`.
- Checkpoint pipeline `stepwise-ms3-checkpoint-pipeline-20261031-d` and its actual T4 child
  `1892298200467898368` both returned SUCCEEDED. W&B run `p27jegkt` is Finished.
  Training: 64 examples, maximum-length padding, batch 2/accumulation 4, 197.3185 seconds.
  Peak allocated GPU memory: 2,721,626,112 bytes. Eight attempted optimizer steps and two
  scheduler advances reflect initial FP16 gradient-scaler skips. This is an engineering
  validation, not a quality improvement claim; eight-record MAE is 1.3125.
- CPU tokenization audit with the pinned tokenizer finds every selected formal record within
  the project context cap: 5,604 train, 128 validation, 96 test. Maximum training length is
  848 tokens; average 497.3. No truncation or context exclusion is expected for this snapshot.
- Formal workflow submitted as `stepwise-ms3-formal-20261031-a`, child
  `2556297670528335872`, with a four-hour running timeout, one Spot T4, batch 4/accumulation 2.
  Checkpointed batch-2 pressure testing at 1,536 tokens left substantial memory headroom;
  the actual formal lengths are smaller. Formal batch-4 peak memory remains to be observed.
  Log: `/tmp/stepwise-ms3-formal-pipeline-a.log` in Cloud Shell.
- Serving is still pending. `ms3/release.py` requires a successful formal pipeline, matching
  immutable training image and completed 96-record receipt. It verifies a private preview,
  real prediction, unchanged service IAM and existing rubric readiness before moving traffic.
- Gemini/RAG final comparison: 96/96 valid after 31 retained transport retries, macro MAE 1.423177.
  Reported tokens correspond to USD 5.59 when all are valued at Gemini 3.8 introductory rates.
  Seven reported calls used the fallback model, so this valuation is not exact billing.
- A training-median reference predicts 6 in every criterion and has macro MAE 1.464844 on
  the identical frozen 96 test IDs. This baseline uses training labels only.


## Formal infrastructure failure and bounded retry

Formal pipeline `stepwise-ms3-formal-20261031-a` and its child
`2556297670528335872` returned FAILED. The child started at 14:19:28 UTC and
ended at 15:00:04 UTC, with Vertex error code 13: "Internal error occurred.
Please retry in a few minutes." The last application progress was the first
128-record validation pass (62 records completed); there was no reported Python
traceback or CUDA out-of-memory error. The underlying platform cause is unverified.
Its automatic release watcher stopped without building or deploying a serving revision.

One deliberate retry, `stepwise-ms3-formal-20261031-b`, was submitted using
the same immutable `28b953...` image, fixed source `078cc145b402092a95272975f2ddd882f5d16378`,
unchanged data/hyperparameters and batch 4 / accumulation 2. It selects a STANDARD T4,
with a three-hour execution limit, 30-minute pending supervisor and retries disabled.
There are no parallel GPU jobs. This is an infrastructure retry, not test-set tuning.

The public frontend preview `dpl_7np6Tuh4ZD5c5AHaFDW5cFpuWXQq` is READY.
Cloud Shell verified HTTP 200 for `/research.html`, `/research-example.json`,
`/static/research.js` and `/api/ready` (359 rubric points). Browser example loading
works. This is frontend evidence before completed-model deployment.

Current local verification: 196 Python tests passed (one existing deprecation warning),
six gateway tests passed on Node 22.23.4, locked JavaScript dependency audit zero
advisories. The full-image rebuild recipe now copies the quarantine/source assets
and executes the same smoke command as the patch recipe. Actual formal image
`28b953...` already included those assets; the running trainer is unchanged.


The STANDARD attempt `stepwise-ms3-formal-20261031-b` failed before creating a CustomJob:
`RESOURCE_EXHAUSTED`, metric `custom_model_training_nvidia_t4_gpus`. It allocated no
training worker. The same-image Spot retry is `stepwise-ms3-formal-20261031-c`, child
`4365618820824432640`, with a three-hour execution limit. The deployment watcher is
started only after the pipeline exists, with the repository explicitly on `PYTHONPATH`.


## Private CPU engineering preview

Build `5d3235cf-8e34-42e8-89d4-c0f2461f461b` succeeded and produced serving image
`us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-serving@sha256:bd2ffb73e87bc25c304c9ac51983da7a910abfc938bbddcce378c805a99304f1`.
Revision `stepwise-api-00062-qis` uses the completed 64-example adapter (`p27jegkt`)
on a private, no-traffic preview. Its original-example response was TR 8, CC 7, LR 7,
GRA 8, with a valid request ID and matching run identity. This is an engineering
response, not a quality claim or the formal release. Readiness returned 359 points;
service IAM and 100% live traffic to `stepwise-api-00060-bil` remained unchanged.

The first request's completion event took 67.305 seconds including initialization,
while generation itself took 15.755 seconds. `cpu-serving-pilot.json` and
`cpu-request-log.json` retain the actual correlated evidence. The formal release
watcher now explicitly expects this reviewed inactive preview as latest-ready while
still requiring the original revision to hold all live traffic.

Formal retry `-c` is RUNNING on child `4365618820824432640`, W&B `u43ejiqy`.
Its 96-example unadapted benchmark completed at 15:29:22 UTC and training then began.
Artifact attempt: `gs://stepwise-ms3-output-238092527041/stepwise-ms3-formal-20261031-c/training/attempt-ac88c6db194b459ebd5a6bbac1ef772d`.


## Stalled formal attempt and recovery implementation

Attempt `stepwise-ms3-formal-20261031-c` stopped emitting training activity after
16:14:50 UTC, at epoch 0.5767 (recorded step 404). W&B runtime also stopped updating.
After more than five minutes without activity, cancellation was requested; the exact
underlying cause remains unverified. Vertex confirmed `JOB_STATE_CANCELLED` at
16:22:20.927659 UTC and `PIPELINE_STATE_CANCELLED` at 16:22:27.761823 UTC.
The release watcher stopped; no formal serving release occurred.

Recovery support now saves complete Trainer checkpoints every 64 recorded steps and
uploads them to a separate create-only prefix before final artifact upload. A final
manifest binds every file by SHA-256 and includes the training fingerprint. The fingerprint
binds model revision, frozen source/splits, training plan, precision and immutable image.
Recovery restores optimizer, scheduler, random states and FP16 scaler as well as the
adapter. There is no new IAM, object listing, overwrite or deletion permission.

The next intended attempt uses existing us-west1 Spot quota with n1-highmem-4 to provide
more host memory and a different region. Statistical hyperparameters and test IDs remain
fixed. The new build must pass Linux tokenizer, gradient and resume equivalence checks
before another paid training submission. Original image `28b953...` is the pinned parent
for this patch, preserving the validated dependency stack.


## Recovery-enabled west-region submission

Build `242bd5bf-8b65-481a-a137-6800dcd33e69` succeeded. Image:
`us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:fa41eaaee42baf36f12ee74402d12c8f7efbf9c4b5a6145d1e742524a43e15de`.
Trainer source: `22d01dbe2daca0cd31c8f5d61507b74004eb1026`; uploaded source archive SHA-256:
`ddf0998a1e56d8f15d10fafcf38ef5fc3e71dd42eba4496aff7c57a6e778a449`.
The build repeated numerical loss/gradient checks and uninterrupted-vs-resumed LoRA
parameter/optimizer/scheduler equivalence on Linux. Current unit suite: 202 passed.

Pipeline `projects/238092527041/locations/us-west1/pipelineJobs/stepwise-ms3-formal-20261031-d-west`
is RUNNING; child `projects/238092527041/locations/us-west1/customJobs/3375652498596429824`
is initially pending. It requests one Spot T4 on n1-highmem-4, batch 4 / accumulation 2,
with a three-hour running limit, disabled automatic retries and a 30-minute pending
supervisor. Existing source/data/model/statistical hyperparameters are unchanged.
The controller is `/tmp/stepwise-ms3-recovery-formal.log` in the authorized Cloud Shell.
It only releases after complete epoch/steps, exact used counts, successful pipeline and
child, matching immutable image, and private-preview verification. There is no new IAM.

## Single A100 fallback (2026-10-31 UTC)

West T4 was still in preparation, not training; its controller was stopped and both child and pipeline cancellation requested before a new GPU submission. The existing project has 8 Spot A100 quota in us-central1; no ordinary GPU quota was found. The next single-GPU plan uses a2-highgpu-1g (12 vCPU, 85 GiB, one A100 40GB), same frozen data, immutable recovery image and batch4/accumulation2, maximum 2 hours, retries disabled. Operator-only DAG changes parameterize the accelerator and region; the trainer image remains fa41eaa / source22d01db. USD5/node-hour is a conservative planning allowance, not a bill or SKU quote. The planned cumulative envelope is approximately USD30, including prior attempts and reserve.

## User-directed score-covered subset (2026-10-31 UTC)

The user explicitly allowed using part of the data provided every score band is covered. While the first A100 job was still PENDING in platform preparation, its release controller was stopped and both child and pipeline cancellation requested. No training activity or W&B run was observed. The new fixed plan samples 2,048 rows from the isolated 5,604-row training pool only. Every observed numeric band in each of TR/CC/LR/GRA has at least min(8, available) records; rare bands are retained first, then remaining half-band mean-label strata are sampled proportionally. This covers 13/11/6/6 distinct bands respectively. No absent band is synthesized. The validation/test files and frozen 96 test IDs remain byte-identical. Selection is deterministic at seed215 and checked by SHA-256 before training. The full-data config remains historical; config-subset.json is the new formal plan. No test results informed this user-requested scope change.

The subset image build `4ebd811a-b95a-4ae7-baa0-3519b6105bd0` passed its Linux tokenizer, loss/gradient and recovery checks. Its immutable digest is `sha256:5faef7e28cf12f6040d5cc5568b687e0fc96a0c01ec755effe286d0b1794f40d`, built from source `5180d43603570fc12251adfc322d8d684509dea7`; source archive SHA-256 `ddd811b639399089bc342cbbb0cc152a94350afa9bc6df1f510d91fc3eb45090`. Both earlier A100 pipeline and child were verified CANCELLED before submitting `stepwise-ms3-formal-20261031-f-subset` in us-central1, single Spot A100, 90-minute running cap and no automatic retries.

## Completed formal run and live delivery (2026-10-31 UTC)

Pipeline f-subset and CustomJob8848872406429728768 both SUCCEEDED; W&B trskirwz is Finished. All 2,048 training, 128 validation and 96 test records were used; one epoch, 256 recorded steps, 250 scheduler advances, 1,240.8737 trainer seconds, 2,960,911,360 peak GPU bytes. The actual first recovery checkpoint’s nine files (3,888,704 bytes) passed all object-size/hash checks; no remote GPU resume was performed.

All six result files were transferred with a verified compressed-envelope SHA-256 and per-file hashes. Four methods were aligned against every frozen test ID/reference. Adapted MAE1.985677 worsened versus unadapted1.576823 and Gemini/RAG1.423177. LR/GRA were constant4 across96. These negative findings are explicit in the report, UI and presentation; no test-based retuning occurred.

Serving build176ec6cd-57c5-4564-acce-709077df39b3 succeeded. Private preview inference/readiness and unchanged IAM passed before promotion to stepwise-api-00063-hay, serving image sha256:55f859e91cddea9d84236201a092e1050648b719cb566cd3606e819481449c3d. Fresh Vercel production deployment dpl_6jtQPMi5eBudMUBKQYAGUzjVtugc is READY and aliased to stepwise-one.vercel.app. Public prediction/422/readiness checks, actual browser example scoring, same-ID curl/log correlation and eight CPU held-out requests passed. All eight CPU predictions matched GPU values exactly; this is not a full numerical-equivalence benchmark.

An 11-slide English deck with speaker notes passed package/font/layout/embedded-chart/workbook and first-party reimport checks. All full-slide renders were visually reviewed. Actual cloud/UI screenshots, figures, receipts, code and documentation are retained. Estimated completed resources plus USD10 reserve total USD22.83 at conservative rates; not a final invoice. No Canvas submission or message to teaching staff was made.
