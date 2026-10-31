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

“We use one Spot T4, a bounded training duration and no automatic training retries.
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
