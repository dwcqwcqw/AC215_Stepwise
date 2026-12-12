# TF meeting preparation

Suggested presentation split: one person introduces the product and data, one explains
training and evaluation, one covers the cloud pipeline and deployment, and one covers
the API, monitoring and limitations. Agree on actual ownership within the team.
Everyone should be able to explain all four areas, as required by the
[MS3 presentation instructions](https://harvard-iacs.github.io/2026-AC215/milestone3/).

## What changed after MS2?

“We kept the existing rubric retrieval and Gemini writing-feedback experience. We added
a separate Qwen scoring experiment, a Vertex training workflow, W&B tracking and a
prediction endpoint. The new model estimates four criterion bands.”

## Why this model and LoRA?

“We chose the small Qwen3.5-0.8B model to work within our $50 experiment budget. LoRA
updates 319,488 query/value projection parameters while keeping the base weights fixed.
That makes the experiment easier to train and store. We haven't established that this
model matches a larger model or an examiner.”

Code: `ms3/config.json`, `ms3/train.py`.

## What is the training target?

“The input contains the question and essay. The output is a JSON object with TR, CC, LR
and GRA. We calculate loss only on the answer tokens. We don't put the reference scores
or the dataset's generated advice into the model input.”

Code: `messages`, `encoded` and `CompletionTrainer` in `ms3/train.py`;
`ms3/completion_loss.py`.

Token loss measures JSON-token prediction, including formatting. A falling loss is not an
accuracy percentage and does not by itself prove better band scores. The held-out MAE measures
score agreement. Completion rate means the output contains valid numbers, not that they are correct.

## How did we separate the data?

“We removed normalized duplicate essays and grouped related prompts and near-duplicate
essays before splitting. We also quarantined one clear question/essay mismatch from
training. The test pool and selected evaluation IDs stay fixed across models. Grouping
reduces leakage under our similarity rules, although it doesn't prove complete semantic
independence.”

Code: `ms3/data.py`, `data/ms3/exclusions.json`. Evidence: `formal-data-audit.json` and
`data-review.md` in this folder.

## What do the metrics mean?

“We compare predicted criterion bands with the dataset's labels using MAE, bias,
completion rate and agreement within half a band. We compare the same 96 essays for
unadapted Qwen, adapted Qwen and Gemini/RAG. A training-median reference also predicts
6 for every criterion. These are agreements with third-party labels. We still need
examiner-reviewed data to claim examiner accuracy.”

The 96 records cover 12 families, with 68 in the largest family. These averages do not
represent equal coverage of IELTS topics. Failed outputs remain in the all-record
agreement and completion denominators. Gemini's full-feedback request time and Qwen's
GPU generation time measure different work and should not be ranked as equivalent latency.

Code: `ms3/metrics.py`, `ms3/baseline.py`, `ms3/constant_baseline.py`.

## Why gradient checkpointing?

“The maximum-length pressure tests ran out of GPU memory at batches four and two.
Gradient checkpointing recomputes some intermediate results during backpropagation
instead of keeping them all in memory. We also disable training KV caches. We check
the optimized loss and all parameter gradients against a full-logit reference, including
checkpointing and gradient accumulation.”

Code: `ms3/loss_check.py`. The build runs this numerical check before GPU execution.

## What does the pipeline automate?

“One Vertex pipeline task launches our containerized workflow. It verifies the source
checksum, prepares the grouped splits, trains the adapter, evaluates before and after
training, and uploads artifacts to a unique attempt folder. Caching and automatic job
retries are disabled for this experiment. The launcher also cancels a job that stays in
the Spot queue beyond its pending deadline.”

Code: `ms3/pipeline.py`, `ms3/job.py`, `ms3/launch_pipeline.py`.

## How does serving work?

“The browser uses the existing same-origin Vercel gateway. Its short-lived federated
identity calls the private Cloud Run service. The research scorer uses an isolated CPU
model environment inside that container. We separate it because the retrieval and model
libraries require incompatible Hugging Face Hub versions. A private pipe connects the
API to the model process.”

Code: `api/gateway.mjs`, `shared/research_scorer.py`, `ms3/serve_worker.py`.
The release script checks a private preview with an actual prediction before switching traffic.

## What do we monitor?

“We log request IDs, routes, response status and elapsed time. The logs omit essay text,
query strings and authorization headers. The gateway forwards the request ID so we can
find a public request in the backend logs. Vertex state and W&B cover training progress.
HTTP success alone doesn't verify the semantic quality of a generated response.”

Code: `shared/monitoring.py`. Access commands: `api.md` and `ms3/monitor.py`.
The project's log bucket is in `us-east4`, even though serving and training use other regions.

## How do we control cost?

“We use one Spot A100, a bounded training duration and no automatic training retries.
Serving uses CPU with zero minimum instances. We retain failed experiments so their
cost and failure modes remain visible. The Gemini receipt contains reported token usage
valued at published rates, which we distinguish from the final cloud bill.”

## What should happen next?

“We would build a more balanced benchmark, obtain examiner-reviewed labels and check
whether the scores are useful to learners. The existing rubric-based feedback stays the
established experience while we validate the research scorer.”

## Implementation assistance

Codex assisted with code, infrastructure operation, data inspection, documentation and
verification. The team should review the implementation and actual receipts before presenting
its design or attributing individual contributions.


## How can training recover from an interruption?

“Activation checkpointing saves GPU memory by recomputing intermediate results.
Recovery checkpoints save our place in training. Every 64 recorded steps we save the
adapter, optimizer, learning-rate scheduler, random states, trainer position and FP16
loss scaler. We upload those files to a unique recovery prefix, then write a manifest
with their SHA-256 hashes. A checkpoint is usable only after that manifest is complete.”

“Resume uses the same immutable image, data fingerprints, model revision, precision and
training plan. Trainer restores the saved state and skips already-trained batches. Our
CPU numerical check compares uninterrupted training with a fresh Trainer restored after
two steps, with nonzero dropout. Parameters, optimizer moments and scheduler state agree.
Actual cloud publication and any GPU resume need separate execution evidence.”

Code: `ms3/recovery.py`, `ms3/recovery_check.py`, `ms3/train.py`.
The runtime reads explicit object paths and creates new objects; it does not need bucket
listing, object overwrite or deletion permissions.

## Why change region and host memory?

“The first formal run returned Vertex internal error 13. A later run stopped updating
its training logs and W&B activity, so we cancelled it after checking the stall. We don't
have a proven underlying cause. The next attempt uses another region's existing Spot
quota: one A100 with more host RAM. The model, frozen data, FP16 precision, effective batch and statistical
hyperparameters stay the same. We changed the compute device, not the evaluation sample or training plan. Durable checkpoints reduce the work lost if it stops again.”

More host RAM is separate from GPU VRAM. Recovery checkpoints are separate from activation
checkpointing. A resumed Trainer's runtime/loss/speed summary covers the continuation and
can use global/planned denominators; use restored per-step curves and the full compute ledger.

## What did we actually verify in the private CPU preview?

“We sent an original example essay to the real model and got four scores and the correct
training run ID. We matched its response request ID to a Cloud Logging event. The first
backend request took about 67 seconds including model loading; generation itself took
about 16 seconds. These are a few observations, not a latency benchmark. We also tested
the existing Gemini feedback and one-pass target writing flow on that same runtime.”

Evidence: `cpu-serving-pilot.json`, `cpu-request-log.json`, `legacy-preview-verification.json`.
These preview results use the 64-example engineering adapter, not a completed formal adapter.
The formal benchmark uses GPU FP16 while serving uses CPU FP32; contract verification alone
does not establish complete numerical equivalence across hardware.

## Why use a training subset?

“We kept the first formal experiment small: 2,048 essays from the separate training pool. It is a fixed, reproducible sample. Every score band present in each of the four criteria is covered by at least eight examples, or all available examples when that band has fewer than eight. We do not invent missing bands. The validation and test sets stay separate, and we keep the same 96 test IDs for every model. This makes the experiment cheaper without letting test results influence the sample.”

Code: `ms3/subset.py`, `ms3/config-subset.json`; evidence: `docs/ms3/training-score-coverage.md`.

## Did fine-tuning improve the scores?

“No. On the same 96 essays, the adapted model's average criterion error was 1.986 bands, compared with 1.577 for the original Qwen and 1.423 for Gemini/RAG. All methods returned valid outputs. The token loss fell, but token loss and numeric score error measure different things. Giving each family equal weight changes the Qwen ordering, and Gemini is still better. We keep the trained scorer as an experimental demo and keep Gemini as the main feedback flow. We did not retune on the test results.”

The next experiment should select by validation band MAE, with a better-balanced, examiner-reviewed evaluation set. The current experiment does not isolate the cause of the degradation. Coverage of rare labels is a training-sample property; it is not proof that every score band is predicted well.
