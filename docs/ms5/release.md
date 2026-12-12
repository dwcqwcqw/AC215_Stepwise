# Stepwise release verification · December 12, 2026

## What ran

The [MS5 code commit](https://github.com/dwcqwcqw/AC215_Stepwise/commit/b3b9acc8605d353b27aba69d8d4180b4899c19f1) passed the [push workflow](https://github.com/dwcqwcqw/AC215_Stepwise/actions/runs/48920572399). Both test jobs passed. The branch restriction skipped the main-only deployment job. The first deployment used Cloud Build and the same GKE rollout and scoring check as the workflow.

| Check | Observed result |
| --- | --- |
| Python unit and integration | 324 passed, 3 optional experiment tests skipped. [Backend coverage](coverage.md) was 1,310 of 1,621 lines (80.81%). |
| Node and Playwright | 6 Node tests, 2 browser flows with deterministic responses and 1 Compose browser test with the actual MoE passed. |
| Container checks | Ingest, chunk, index, API and web each ran an isolated unit test. The Compose pipeline indexed and queried the official PDFs against Qdrant. The NGINX image ran a configuration test. |
| [GKE scaling](scale.log) | Ready replicas changed from 1/1 to 2/2 and back to 1/1 in the stepwise namespace. Both pods were Running with zero restarts at the peak. |
| [Model release](calibration.json) | 256 fitting essays, 128 evaluation essays, 512 criterion comparisons. The artifact built locally and in GitHub Actions had identical SHA-256 hashes. |
| [Candidate check](candidate.json) | Verified scoring, rubric-grounded feedback, generation, model commentary and an independent rescore through the private tagged endpoint before switching traffic. |
| [Public API](public.json) | Verified both streaming routes through the public domain and confirmed that a new blind scoring request reproduced the four reference scores exactly. |
| [Public browser](browser.log) | Submitted a sample, generated a model essay, checked all four score differences and downloaded the result. At 390 pixels the document had no horizontal overflow. |

## Calibration evaluation

The original file order overrepresented band 4. That preliminary sample was discarded. The released sample comes from a seeded shuffle of the hash-verified Writing9 training file. It excludes exact normalized prompt families in the MS3 manifests, including the blind set. This check does not rule out paraphrased duplicates or biases in third-party labels.

| Metric | Measured MAE in bands | Release limit |
| --- | ---: | ---: |
| Frozen scorer on the same 128 essays | 1.169 | Baseline |
| Calibrated macro average | 1.087 | ≤ 1.20 and ≤ baseline |
| Task Response | 1.148 | ≤ 1.50 |
| Coherence and Cohesion | 0.891 | ≤ 1.50 |
| Lexical Resource | 1.027 | ≤ 1.50 |
| Grammatical Range and Accuracy | 1.281 | ≤ 1.50 |

The reduction was 0.082 bands on this sample. The labels are not official examiner judgments. The MS3 blind comparison used a different cohort.

## Public result

![A browser run comparing the draft and the independently rescored model essay](comparison.png)

[Mobile layout](mobile.png) · [Public app](https://stepwise-one.vercel.app/) · [Verified QR code](stepwise.png)

The browser and API checks generated separate model essays. Their individual scores can differ. Within a run, the independent rescore must reproduce the scores for the exact returned text.

## Release identifiers

- GKE Autopilot cluster `stepwise-ms5`, region `us-central1`, namespace and deployment `stepwise`
- Cloud Build `43a73d6b-460f-43c9-8ebe-c24b1522c5ff`
- App image `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms5@sha256:f2bb40e4ff2867281341b3777d919bef39e9793194077f93af65168852b4b5d7`
- Calibration artifact SHA-256 `38c948f3a2f6b187e817debd289dcf0761fe0fb825c5415bbae49016e1a9bfc2`
- Rubric index `74c9d9852495151d`, 359 entries
- Cloud Run proxy `stepwise-api-00074-yiw` at 100% traffic, previous backend `stepwise-api-range-8914089`
- Vercel production `dpl_6ajd8H8iDxNVQj6oifsqkp4A8ew5`, previous deployment `dpl_ETjzi8d2AyA8SEX2LQaVFnnWeFPs`
