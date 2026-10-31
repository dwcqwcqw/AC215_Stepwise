# MS3 execution state — in progress, 2026-10-31

This progress record does not claim completed training, pipeline execution or deployment.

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
- The 96-record Gemini/RAG first pass completed with 65 valid responses and 31 transport failures
  (29 URL errors, one timeout and one remote disconnect). First-pass metrics remain separately
  preserved. One transport-only retry is running on the same deployment snapshot and IDs,
  retaining all earlier attempts. Reported successful-call token usage estimates USD 3.77 at
  the current nominal token rates, before uncaptured retries and other resources.
- The Vertex pipeline compiles locally; execution is still outstanding. Minimum pipeline storage-read and nested-job identity permissions may need separate approval; no broader IAM grant has been made.
- Trained research API route and structured request logging are implemented and locally tested;
  deployment remains outstanding. The established Gemini/RAG flow remains the baseline.

## Resource scope

Project `stepwise-ac215-20261010`, project number `238092527041`. Existing runtime identity:
`stepwise-runtime@stepwise-ac215-20261010.iam.gserviceaccount.com`.
The user explicitly approved only resource-scoped `roles/storage.objectCreator` on
`gs://stepwise-ms3-output-238092527041` and `roles/secretmanager.secretAccessor` on
`projects/238092527041/secrets/stepwise-ms3-wandb`. No credential values are stored in source.
No broader IAM grant is authorized by this record.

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
- Gemini/RAG final comparison: 96/96 valid after 31 retained transport retries, macro MAE 1.423177.
  Reported tokens correspond to USD 5.59 when all are valued at Gemini 3.8 introductory rates.
  Seven reported calls used the fallback model, so this valuation is not exact billing.
- A training-median reference predicts 6 in every criterion and has macro MAE 1.464844 on
  the identical frozen 96 test IDs. This baseline uses training labels only.
