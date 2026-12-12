# Stepwise MS3: integration and deployment

**Completed execution.** [W&B run trskirwz](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/trskirwz) completed all 256 planned steps and one epoch on 2,048 essays. The trained model is deployed through the [public research scorer](https://stepwise-one.vercel.app/research.html). See the [training receipt](qwen-formal-receipt.json), [release receipt](release-receipt.json) and [real public API checks](public-verification.json).

## What MS3 adds

MS2 provides the writing workspace, retrieval from official IELTS guidance, Gemini draft
feedback and target essay generation. MS3 adds a separate experimental Qwen scorer, with
containerized training, W&B tracking, an automated Vertex workflow, a deployment procedure,
a prediction endpoint and structured request logs. Generated target essays retain the
existing write-once, qualitative-commentary policy. The experimental model estimates four
criteria; it does not replace the established feedback flow.

```mermaid
flowchart LR
  U[Writing workspace] --> V[Vercel gateway]
  V -->|Existing OIDC identity| A[Private Cloud Run API]
  A --> Q[Isolated CPU Qwen worker]
  A --> R[Existing rubric retrieval and Gemini]
  P[Vertex Pipeline] --> T[Single A100 training task]
  T --> W[W&B experiments]
  T --> S[Private attempt artifacts]
  S --> D[Preview verification and deployment]
  D --> A
  A --> L[Cloud Logging request events]
```

## Data and label limitations

The pinned dataset is `chillies/ielts-writing-task2-essays`, revision
`fa42fa7a2b02941e002cfbf5146c3176ba21f413`. Its 8,049 rows become 8,042 after
normalized deduplication. Manual alignment review identifies one clear question/essay
mismatch in training. Quarantining that row leaves 8,041 usable essays: 5,604 training,
1,241 validation and 1,196 test records. Related prompts and near-duplicate essays are
assigned together in 238 families before selection. The approximate 80/10/10 allocation
applies to groups; record counts differ because group sizes vary.

At the user's request, the formal experiment uses 2,048 deterministically selected training rows from the 5,604-row training pool, 128 validation rows and the same 96 frozen test IDs. Every observed band in each of the four criteria has at least min(8, available) examples: rare bands are covered first, then the remaining sample follows proportional half-band mean-label strata. The train-only selection and per-band counts appear in [the coverage audit](training-subset-coverage.json). Missing source bands are not synthesized. All selected records fit the 1,536-token cap under the pinned
tokenizer; the longest training prompt plus 64 reserved output tokens has 886 tokens. Test context failures would still
count as failures. The sample covers 12 families, with 68 of its 96 essays in one family.
We report both essay-weighted and equal-family summaries, and do not infer broad topic
generalization from this sample.

The publisher declares CC BY 4.0 and attributes the essays to Writing9. Upstream reuse rights
and examiner correctness have not been independently verified. Overall-band discrepancies
are flagged, and overall bands are excluded from the four-criterion targets. Raw essays and
prediction-level evidence remain private. See [data review](data-review.md),
[formal audit](formal-data-audit.json), [manual review](manual-alignment-review.json)
and [context audit](context-length-audit.json).

## Training method and reproducibility

The text-only model is `Qwen/Qwen3.5-0.8B`, pinned at
`2fc06364715b967f1860aea9cf38778875588b17`. LoRA adapts query/value projections with
rank 8, alpha 16 and dropout 0.05, training 319,488 parameters. The fixed plan uses one
epoch, seed 215, learning rate 0.0002 and effective batch eight. Hardware batch four with
accumulation two runs on one A100 with FP16 and non-reentrant activation checkpointing.
Multi-GPU execution is unnecessary for this model and budget.

Question and essay tokens are masked from the completion loss. Only answer-token positions
produce vocabulary logits. Numerical checks compare the loss and every parameter gradient
with full-logit causal training, including accumulated and checkpointed gradients. These
checks validate the numerical objective; they do not establish scoring quality. FP16 can skip initial overflowed optimizer attempts. The completed run records 256 attempted steps, 250 scheduler advances and epoch 1.0. Trainer runtime was 1,240.8737 seconds; the billing-resource ledger also includes preparation and evaluation. Peak allocated GPU memory was 2,960,911,360 bytes (about 2.76 GiB).

The immutable formal training image is
`us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:5faef7e28cf12f6040d5cc5568b687e0fc96a0c01ec755effe286d0b1794f40d`,
built from trainer source `5180d43603570fc12251adfc322d8d684509dea7`. The pipeline task
verifies the dataset digest, prepares and validates the splits, benchmarks unadapted Qwen,
trains LoRA, evaluates the same test IDs, and uploads a unique attempt folder. Caching and
automatic training retries are disabled. [The runbook](../../ms3/README.md) provides commands,
runtime credentials, resource scope and rebuilding instructions.

## Evaluation

The comparison measures agreement with third-party labels, not examiner accuracy.
The training-median predictor uses training data only. Gemini/RAG is the existing full
feedback service. Qwen uses greedy generation of four numeric criterion estimates. Formal benchmarks use
A100 FP16; deployment uses CPU FP32. A deployment contract check does not establish
full CPU/GPU prediction equivalence.

| Method | Frozen test rows | Macro criterion MAE | Equal-family MAE |
| --- | ---: | ---: | ---: |
| Training median | 96/96 valid | 1.464844 | 1.289982 |
| Existing Gemini/RAG | 96/96 valid | 1.423177 | 1.141595 |
| Unadapted Qwen | 96/96 valid | 1.576823 | 1.715431 |
| LoRA-adapted Qwen | 96/96 valid | 1.985677 | 1.640390 |

The adapted model worsened essay-weighted MAE from 1.576823 to 1.985677, and also underperformed Gemini/RAG and the constant median. In this test it returned LR=4 and GRA=4 for all 96 essays; [aggregate prediction behavior](prediction-distribution.json) records this limitation. Equal-family MAE reverses the Qwen ordering (1.640390 adapted versus 1.715431 unadapted), while both remain worse than Gemini/RAG (1.141595). This sensitivity reinforces the sample-imbalance limitation. The experiment does not isolate the cause. Completion-token loss includes JSON syntax and differs from numeric band error; falling loss alone does not establish scoring improvement. No test results were used to retune or reselect a model. The deployed scorer remains a research demo, and the main feedback flow retains Gemini. A future experiment should select by validation band MAE and use better-balanced, examiner-reviewed labels.

Gemini returned 65 valid first-pass responses; one retained transport-only retry recovered
the remaining 31, resulting in 96 valid responses. Both first-pass and completed receipts
remain available. Successful full-feedback requests had median latency 28,928 ms, including
transport and qualitative feedback. This is different work from Qwen generation, so the
latencies are not directly ranked. The final comparison verifies exact ID/reference pairing and retains invalid outputs in completion and all-record agreement metrics.

## Deployment and observability

The research route is `POST /api/research-score`. The public same-origin gateway uses the
existing Vercel identity federation to invoke private Cloud Run. A separate Python environment
hosts the CPU model because Transformers 5 and the established retrieval environment require
incompatible Hugging Face Hub versions. The worker communicates through private pipes, has
a 280-second response deadline and opens no additional network listener.

The guarded release requires successful formal pipeline and child-job states, matching image
and test fingerprints, a completed receipt, private service IAM and unchanged live traffic.
It verifies readiness and a real original demonstration essay on a private preview before
promotion. Cloud Run uses four CPUs, 8 GiB, concurrency one, a 300-second request timeout,
zero minimum instances and one maximum instance. A failed post-promotion readiness check
restores the previous live traffic.

A private CPU engineering preview using the completed 64-example adapter returned a real
four-score response with matching model/run provenance. Its first request took 67.305 seconds
in the backend completion log, including worker/model initialization; the model generation
portion was 15.755 seconds. These are one-request observations, not latency percentiles or
formal-model quality results. Formal deployment is verified separately: public demonstration scores are {'TR': 6, 'CC': 6, 'LR': 4, 'GRA': 4}, with training ID `trskirwz` and request ID `0be58644c2b74b89a547364c1ee50011`. Missing, blank and over-context requests returned 422, and the official retrieval index remained ready at 359 points before and after. [Public verification](public-verification.json) contains the real response.

An eight-example [public CPU serving check](serving-sample-verification.json) reproduced the four GPU predictions exactly for all eight frozen held-out IDs. Median successful full request time was 7,751.5 ms. This is a small operational sample, not a full CPU benchmark or proof of complete hardware equivalence.

The actual [curl response](curl-verification.json) and [Cloud Logging entry](public-request-log.json) share request ID `7749f8d143f64456a1862a0289a8847d`, revision `stepwise-api-00063-hay` and HTTP200.

Each response records route, method, status, elapsed time and request ID. The gateway forwards
the request ID for correlation with Cloud Logging. These completion events exclude essay
text, query strings and credentials. The project stores logs in `us-east4`; explicit bucket/view
queries are documented in [the API guide](api.md). HTTP status does not capture every possible
semantic error inside streamed feedback.

## Validation, failures and budget

Private deployed regression checks also verified an actual Gemini draft response with all
119 descriptor decisions and 20 skill details, and a 300-word target-6.5 generated essay
with 20 qualitative details and no numeric rescoring. See
[the regression receipt](legacy-preview-verification.json).

Local verification currently includes 206 Python tests, six JavaScript gateway tests on the
production builder's Node 22.23.4, zero advisories in the locked npm dependency tree and the
actual tokenizer/loss/gradient smoke checks. The public frontend preview serves the page,
original example, JavaScript and 359-point readiness response successfully. These checks
remain separate from final real-model deployment evidence.

The 64-example engineering workflow completed on T4 and verified the data/training/artifact
path. Earlier failures exposed tokenization assumptions, CPU fallback and GPU memory use;
the corresponding fixes are retained. The first formal job failed with Vertex internal
error code 13. A STANDARD-T4 attempt then failed before training because that quota was
unavailable. Attempt `-c` was later cancelled after activity stopped at 57.7%, without a completed
formal adapter. Its underlying stall cause is unverified. The recovery-enabled image saves complete adapter, optimizer, scheduler, RNG and FP16 scaler state every 64 recorded steps, committing a hash manifest last. CPU and Linux-container checks verified exact continuation against an uninterrupted tiny-model run. West T4 preparation was cancelled before requesting one Spot A100 in us-central1. Following the user’s subsequent request to reduce data size, the final 2,048-example score-covered training subset was frozen before its run. Validation/test fingerprints remained unchanged. [Execution history](execution-state.md) retains
all attempts and their states.

The user authorized an incremental USD 50 budget. The repository retains completed/cancelled/failed training allocations as a resource ledger,
not an invoice. The subset A100 run has a 90-minute execution limit and a separate 30-minute
pending supervisor. Reported Gemini usage has nominal value USD 5.58690825, excluding
unreported failed-request usage and unresolved fallback/caching price differences. Build,
storage, serving and pipeline charges also count toward the budget. The two real legacy
verification requests added six reported Gemini calls, nominally USD 0.079611.
[The completed resource estimate](cost-planning.json) values all terminal training allocations conservatively at USD2/T4-node-hour and USD5/A100-node-hour. Together with nominal Gemini usage and a USD10 reserve for build, pipeline, serving and initial storage, the estimate is USD22.83, below the USD50 authorization; it is not the final billed amount. Final billed cost has
not been retrieved. See [compute ledger](compute-ledger.json) and
[Gemini usage receipt](gemini-baseline-metrics.json).

## Team presentation

The team comprises Bei Li, Ernest Ferdian, Dimitris Pipinis and Xiahui Huang. Suggested
presentation areas are data/product, model experiments, cloud workflow, and API/monitoring.
These are proposed work areas, not verified individual contribution claims. Every member
must understand the full implementation for TF questions. Implementation and documentation
received Codex assistance. [TF preparation](tf-prep.md) supports the 15-minute presentation.

## Actual results and evidence

![Actual training and validation loss](learning-curves.png)

![Paired four-model comparison](comparison.png)

The loss chart uses actual Trainer history. It measures completion-token loss, not IELTS accuracy. The agreement chart uses the same 96 IDs and reference labels for all models. A smaller error is closer to this dataset's labels; it is not an official examiner validation.

![Finished formal W&B run](evidence/formal-wandb-finished.jpg)

![Successful Vertex workflow](evidence/formal-pipeline-succeeded.jpg)

![Public research scorer](evidence/research-scorer-live.jpg)

![Actual public curl response](evidence/public-api-response.jpg)

[English presentation with speaker notes](slides/Stepwise_MS3_Presentation.pptx) provides an 11-slide, 15-minute walkthrough.

![Correlated request completion log](evidence/request-log.jpg)
