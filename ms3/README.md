# Milestone 3 — implementation in progress

Base: `77f44704bbe8ba5ef0df4626d4168fc8364f3465`, the remote `bei-li` head verified on 2026-10-31.
Changes are published on `milestone3` in this checkout. The older dirty `stepwise` checkout was not altered.

## Current status

The 64-essay engineering run succeeded on a Tesla T4 with CUDA 12.4. Training took
96.17 seconds. Both eight-record predictions and the saved adapter are recorded by
[W&B run 5kgcqkpu](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/5kgcqkpu).
This engineering run tests execution and does not establish improved scoring quality.
The earlier tokenizer and CPU-fallback failures are documented in the execution record.

The matching 96-record Gemini/RAG comparison completed with valid responses for all records
after one transport-only retry of 31 failed requests. First-pass failures remain separately
preserved. Macro criterion MAE is 1.4232 against third-party labels, with a 28.9-second median
successful full-feedback request. See `docs/ms3/gemini-baseline-metrics.json`.

A full-logit reference test confirms the optimized completion loss and accumulated gradients.
The Linux training-image build repeats the checks before paid GPU execution, including
non-reentrant gradient checkpointing. The 64-record maximum-length pipeline validation
succeeded with batch 2 and a 2.5 GiB GPU-memory peak. Both the Vertex pipeline and its
training child returned SUCCEEDED; W&B run `p27jegkt` is Finished.
Formal 5,604-record training is running as `stepwise-ms3-formal-20261031-a`, with
checkpointing, batch 4/accumulation 2, a single Spot T4 and a four-hour running limit.
The deployed research scorer remains outstanding.

Total authorized incremental budget: **USD 50**.
The remote `milestone3` branch is updated using the existing Git credential configuration.

## Changes from MS2

- `ms3/data.py`: validates the four labels, removes normalized essay duplicates and groups near-identical prompts and essays before deterministic 80/10/10 group allocation. Realized record proportions may differ because whole groups stay together.
- `ms3/train.py`: completion-only LoRA training, W&B experiment tracking, validation loss and identical held-out evaluation before/after training. Advice/highlights and labels never enter the assessment input.
- `ms3/metrics.py`: criterion MAE, bias, completion rate and within-0.5 agreement. Invalid outputs remain in the all-record agreement denominator.
- `ms3/job.py`: checksum-verified download, preprocessing, training/evaluation and artifact upload in one cloud workflow. Runtime W&B credentials are obtained from Secret Manager, never embedded in the image or repository.
- `ms3/submit.py`: dry-run custom-job specification with a bounded runtime and a preflight budget estimate. This is **not** a billing hard cap; the operator must account for all jobs, builds, storage and evaluation calls cumulatively before executing.
- `ms3/pipeline.py`: Vertex AI Pipelines compiler entrypoint. The checkpointed engineering pipeline and its actual training child both succeeded in the cloud.
- `ms3/monitor.py`: pipeline/child state and training logs from the project's actual regional log view.
- `ms3/compare.py`: verifies identical frozen IDs and labels before comparing model predictions, including failures and equal-family summaries.
- `ms3/release.py`: verifies a successful formal training receipt and private Cloud Run preview before switching traffic, with unchanged service IAM.
- `shared/monitoring.py` and the API middleware hook: structured completion logs with request ID, route template, HTTP status and full response duration, without request text or credential/query logging. Streaming completion and sensitive-data omission are tested.

Existing MS2 UI, official-only 359-point RAG, API and deployment are the application baseline.
The pilot open model does not replace the existing Gemini scoring flow automatically.

## Data and model decisions

The MS2 source lock pins `chillies/ielts-writing-task2-essays` revision
`fa42fa7a2b02941e002cfbf5146c3176ba21f413` and SHA-256
`634370b1a7c306bf6154f7294fe0d74f4cc9099243175023da806e2e11614128`.
The 8,278,510-byte download matches that checksum. The publisher declares CC BY 4.0
and identifies Writing9 as the upstream source. This declaration does not establish
the publisher's rights to all upstream essays or examiner provenance of labels.
The user authorized the course research experiment; the publisher-declared license
is its stated basis, with upstream rights and score provenance still unverified. The larger unspecified-license Writing9 collection is excluded.

Sources:
- https://huggingface.co/datasets/chillies/ielts-writing-task2-essays
- https://huggingface.co/datasets/ndtran0101/writing9-ielts-essays
- https://huggingface.co/Qwen/Qwen3.5-0.8B

The proposed first pilot uses Apache-2.0 Qwen3.5-0.8B, pinned at
`2fc06364715b967f1860aea9cf38778875588b17`, instead of the SOW's larger 4B-class
candidate. This is a budget-conscious engineering pilot, not evidence of equivalent
model quality. Dataset labels are experimental third-party targets; results must be
described as label agreement, not examiner accuracy. Prompt/essay mismatch and
score provenance still need manual review. Prepared records remain in ignored
`runtime/`; they are not added to the official rubric corpus or Git.

## Local preparation

```bash
uv venv .venv
uv pip install --python .venv/bin/python pyarrow==20.0.0 pytest==8.4.1
.venv/bin/python -m ms3.data --source /path/to/verified-source.parquet --output runtime/ms3/data
.venv/bin/python -m pytest tests/unit/test_ms3.py
```

Runtime inputs to training: `train.jsonl`, `validation.jsonl`, `test.jsonl`, `audit.json`.
Configuration: `ms3/config.json` (seed, immutable model revision, sample limits, LoRA settings).
`ms3/pilot.json` is a 64-record engineering check; the main configuration selects up to
all 5,604 training records after one confirmed mismatch is quarantined, 128 validation records and 96 held-out test records before
overlength exclusions. The reserved test set remains separate from training.
Overlength records are excluded and counted, never silently truncated. The same held-out
records are evaluated before and after adaptation; failed generations count against completion.

## Cloud execution prerequisites

Before any paid run:
1. Complete existing Cloud account authentication; inspect project billing, training GPU quota and regional availability.
2. Read `docs/ms3/data-review.md`; preserve attribution, private raw data, and the documented limitations.
3. Configure W&B through the user's authorized account; keep API credentials out of source, terminal output and evidence. Inspect the account's regional-availability notice before relying on it.
4. Reuse appropriately scoped service accounts where possible; check access to training, the output bucket and the specific W&B secret. Do not grant broad project roles.
5. Build the image, resolve its immutable digest, verify the installed training dependencies, compile the pipeline, and record current regional cost estimates.
6. Reserve costs for builds, storage, pipeline management and Gemini evaluation; set a job timeout and keep the cumulative total below USD 50. Do not launch both the standalone job and the pipeline accidentally.

The job's successful completion must produce W&B curves, `receipt.json`, prediction-level
outputs, dataset hashes, baseline/adapted metrics and the saved adapter. Cloud evidence
must record job ID, image digest, source commit and actual service responses.

## Work still outstanding

- Finish the formal training run and compare its actual 96-record predictions with the completed Gemini/RAG and median references.
- Verify API deployment/access, monitoring and meaningful integration tests; decide how to expose the trained model without misrepresenting calibration.
- Update root README, evidence and team presentation after actual results exist.
- Provide the final full `milestone3` commit hash for the user's Canvas submission.
