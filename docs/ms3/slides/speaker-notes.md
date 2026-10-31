# Stepwise MS3 speaker notes

English 15-minute team walkthrough; implementation assistance: Codex.

## Slide 1

Introduce Stepwise as our IELTS Task 2 writing-feedback project. We build on the MS2 repository and add a reproducible small-model training and deployment workflow. Source: https://harvard-iacs.github.io/2026-AC215/milestone3/ . Suggested time: 45 seconds.

## Slide 2

MS2 already provides rubric retrieval and Gemini feedback. A learner submits a draft, receives qualitative feedback, chooses goals and requests a model essay at a preset band. MS3 adds a separate experimental scorer trained on third-party essay labels. We preserve the established feedback and generation behavior. Sources: repository docs/report.md, shared/research_scorer.py, services/web/static/research.html. Suggested time: 75 seconds.

## Slide 3

The pinned chillies/ielts-writing-task2-essays snapshot contains 8,049 records. Normalized deduplication removes seven essays. A convenience review identified one clear question/essay mismatch, which we quarantined after assigning groups. Grouping places related prompts and near-duplicate essays in one split. The 8,041 usable records form 5,604 training, 1,241 validation and 1,196 test records. At the user’s request, the formal experiment uses 2,048 training records, 128 validation records and the same 96 frozen test IDs. A deterministic train-only sample retains at least min(8, available) examples of every observed band in each criterion, then fills proportional half-band mean-label strata. Source: docs/ms3/training-subset-coverage.json. Actual context-length exclusions appear in the completed receipt. Publisher declares CC BY 4.0. The Writing9-derived labels are not examiner-verified. Source: docs/ms3/formal-data-audit.json and data-review.md, https://huggingface.co/datasets/chillies/ielts-writing-task2-essays . Suggested time: 100 seconds.

## Slide 4

We pin Qwen/Qwen3.5-0.8B to revision 2fc06364715b967f1860aea9cf38778875588b17. LoRA adapts query and value projections with rank 8 and alpha 16, training 319,488 parameters while keeping the base fixed. Input contains the question and essay, and the target is a JSON object containing four numeric bands. Completion-only cross entropy excludes prompt tokens. A numerical test compares both the loss and every parameter gradient with full-logit causal training, including microbatch accumulation. We use a single A100 with FP16, one epoch, seed 215, learning rate 0.0002 and effective batch eight. The context limit is 1,536 tokens. Source: ms3/config.json, train.py, completion_loss.py, loss_check.py and docs/ms3/completion-loss-validation.json. Suggested time: 100 seconds.

## Slide 5

Chart data are rounded to six decimals for embedded Excel portability; exact values remain in the JSON sources. The chart shows actual exported Trainer loss history for the completed training lineage. The final W&B run is trskirwz. Training used 2048 examples, 128 validation examples and one A100. We keep the learning rate and one-epoch plan fixed. The FP16 scaler can skip initial overflowed optimizer attempts. The receipt records 256 attempted steps and 250 scheduler advances. Numerical objective checks and successful execution do not themselves establish scoring quality. Source: docs/ms3/learning-curves.json and qwen-formal-receipt.json. Suggested time: 90 seconds.

## Slide 6

Native chart data are rounded to six decimals; the report JSON retains exact precision. All four methods use identical test IDs and reference labels. We verify pairing before computing the comparison. All four methods returned 96 valid outputs. Lower MAE indicates closer agreement with these third-party targets. Fine-tuning worsened essay-weighted MAE from 1.577 to 1.986; Gemini/RAG is 1.423. Equal-family MAE is 1.640 for adapted Qwen versus 1.715 unadapted, but both remain worse than Gemini/RAG at 1.142. Different weighting changes the Qwen ordering, so we report both. The experiment does not isolate the reason for the degradation. Token loss and numeric band MAE are different objectives. We retain Gemini as the main feedback experience and do not tune against these test results. It does not establish examiner accuracy. The median reference uses only training-label medians. Gemini/RAG uses the existing full-feedback API. Qwen uses greedy model generation. Their latency measurements cover different work and are not directly ranked. The sample covers 12 families, with 68 records in the largest family. We also report equal-family metrics in the comparison JSON. Sources: docs/ms3/comparison.json, gemini-baseline-metrics.json and training-median-baseline.json. Suggested time: 120 seconds.

## Slide 7

The screenshot records an actual successful Vertex pipeline. One automated task launches the container that verifies and prepares the source data, trains LoRA, evaluates before and after training and uploads a unique artifact attempt. The workflow uses a pinned image digest. Caching and automatic training retries are disabled, and the launcher supervises the Spot queue. Training requests a single A100 on a 12-vCPU, 85-GiB host in us-central1. Separate recovery checkpoints save adapter, optimizer, scheduler, RNG and scaler state every 64 recorded steps. A complete hash manifest and matching immutable image/data/plan are required to resume. The repository records earlier failed or cancelled attempts without claiming a proven underlying stall cause. Source: ms3/pipeline.py, ms3/launch_pipeline.py, ms3/job.py and the formal execution receipt. Suggested time: 90 seconds.

## Slide 8

This is an actual request through the public same-origin gateway. The private Cloud Run service returns four criterion estimates and the completed training run ID. Formal metrics use A100 FP16; this CPU deployment uses FP32. The integration check does not establish full cross-hardware prediction equivalence. We use an original demonstration essay, not a copied training essay. We verify the new image through a private preview before moving traffic. The existing Gemini feedback and one-pass target essay generation remain available. The experimental notice tells learners that these scores have not been calibrated against official examiners. Source: docs/ms3/api.md, the deployed inference receipt, data/ms3/demo-request.json and services/web/static/research.html. Suggested time: 75 seconds.

## Slide 9

Each backend response records a request ID, route, status and elapsed time. The same ID reaches the public gateway response, so we can find a request in Cloud Logging. The new completion logs exclude essays, query strings and credentials. This project stores its logs in us-east4. Training uses one Spot A100 with bounded runtime and no automatic retries. CPU serving uses zero minimum instances. The user authorized a total incremental budget of 50 US dollars. The Gemini baseline has a nominal valuation of 5.59 dollars, which is not the final bill. Sources: shared/monitoring.py, api/gateway.mjs, docs/ms3/api.md and docs/ms3/cost-planning.json. Suggested time: 90 seconds.

## Slide 10

The labels come from a Writing9-derived third-party dataset. The adapted model returned LR=4 and GRA=4 for all 96 test essays. This is an observed failure to discriminate those criteria; training-label coverage did not guarantee predictive quality. We verified their source mapping, but not examiner correctness or underlying essay reuse rights independently. We retain the source attribution and keep raw essays private. The 96-record sample spans 12 families, with 68 in one family, limiting topic generalization. The prototype caps the combined input/output context at 1536 tokens. A useful next step is a topic-balanced benchmark with examiner-reviewed labels, followed by learner utility and prompt-robustness checks. The research model does not automatically replace the established feedback experience. Sources: docs/ms3/data-review.md, split-summary.json, context-length-audit.json and api.md. Suggested time: 75 seconds.

## Slide 11

Suggested division for the team presentation: product and data, model experiments, the cloud workflow, and API monitoring/evaluation. These are work areas, not a verified attribution of individual contributions. Every team member should be prepared to explain all parts of the repository and design decisions during Q&A. Implementation assistance: Codex. Source: https://harvard-iacs.github.io/2026-AC215/milestone3/ and docs/ms3/tf-prep.md. Suggested time: 40 seconds, followed by TF questions.
