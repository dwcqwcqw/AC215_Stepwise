# Registered data-scale follow-up

This round extends the Qwen numeric head's training set from 1,024 to the existing 4,096 distinct lexical prompt families. It follows the unsuccessful [32-family comparison](../writing9-diverse-20261102/results.md); that result remains disclosed. Local training and frozen-candidate inference are complete: selected development MAE is **1.24707**. The independent 16-family control completed: Qwen MAE **1.24219** versus original Gemini/RAG **1.21875**, with all 16 valid for both. The clear-win and deployment gates failed. Final provider allowance was **2.26005 USD** within the 4 USD cap. W&B runs and histories are verified online. No new cloud GPU job or deployment was made. See [results and limitations](results.md).

## Data and evaluation

The source is [ndtran0101/writing9-ielts-essays](https://huggingface.co/datasets/ndtran0101/writing9-ielts-essays), pinned to `07984374ff6dc6738b126dc2b861f5b741ef461a`. The real sources contain 163,575 records, of which 139,511 passed the registered checks. The 2,500 synthetic records lack the required four scores and are excluded. Website labels are noisy; examiner certification and redistribution permission are not established.

The existing 4,096-family training split and 256-family development split retain their record hashes. Selection balances available criterion scores, question types, topics and essay lengths. LR and GRA have no source labels below 4; this experiment cannot establish performance in that missing range. Lexical family grouping and approximate near-duplicate checks reduce overlap without proving zero semantic duplication.

The new primary pilot contains 16 previously unpredicted held-out families: four question types, eleven topic buckets and four length buckets. Its IDs, labels and digest were locked before new model predictions. These families do not overlap the original 32 evaluated families; another 16 remain unused. They are a small, deliberately diverse pilot rather than a population-representative benchmark.

## Local training

The model and inference representation are unchanged: `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`, FP32, eager attention, full essay inputs without truncation, essay-mean and last-token features. Only the prompt and essay are model inputs. The target score and feedback are excluded.

The checked 1,280 original training/development features are reused by exact row identity. The remaining 3,072 are computed locally in batches of two, with fixed padding buckets and checksummed 128-row cache chunks. An eight-row compatibility probe found maximum feature difference `0.0000505447` and identical rounded scores against the old cache. Training-family three-fold cross-validation selects Ridge regularization independently for the four criteria; scalers are fitted within each training fold.

One bounded LoRA control starts from the equivalent combined selected head: rank 8, alpha 16, last full-attention q/v projections, adapter learning rate 2e-4, head rate 1e-5, effective batch 8, at most 32 optimizer steps. This is a short adaptation control, not complete multi-epoch training over 4,096 essays. Selection uses development error only; the frozen candidate wins ties, and a step-zero adapter is not described as selected encoder fine-tuning. Saved adapter deltas, frozen probes, warm-start consistency and checkpoint reload must pass.

## Spending and decision rules

A new paid Gemini control is conditional on at least 0.03 lower development MAE than the previous selected 1.29248046875, with no criterion regressing by more than 0.10. Fresh account balance and all-region historical job checks are also required. The cumulative 50 USD limit applies across rounds and accounts, with at least 10 USD retained for daily operation. The possible new control has a 4 USD cap; no calls are started merely because this plan exists.

Only after candidate files and inference code are frozen may one fresh Qwen test inference run. A control must preserve the deployed Gemini assessment, mandatory official context and retry behavior. Both systems require all 16 valid outputs; incomplete control output cannot be counted as a model win.

The registered clear-win rule requires absolute MAE improvement of at least 0.15, relative improvement of at least 10%, positive lower endpoints for paired-family 95% and 97.5% bootstrap intervals, and no criterion MAE regression above 0.10. Passing a small site-label pilot would still not prove examiner accuracy or universal superiority. Deployment additionally requires actual selected Qwen encoder fine-tuning, CPU artifact validation, real-provider flow checks and a fresh budget review.

`ms3.scale_budget.review` checks supplied, independently collected budget evidence: both timestamps within two hours, all historical jobs terminal across the three used regions, retained previous compute/API allowances, finite amounts, and actual available credits after unbilled and planned costs. It preserves the 10 USD daily reserve and one additional unallocated dollar under the cumulative cap. The helper does not collect cloud state, authorize paid calls or substitute test fixtures for an actual balance review.

## Reproduction and evidence

The exact local environment is recorded in `numeric-environment.json` and [numeric-local-requirements.txt](../../../ms3/numeric-local-requirements.txt). Raw essays, private run artifacts and model weights remain ignored. Commands run from the repository root:

```sh
.ms3-local-test/bin/python -m ms3.qwen_scale --stage probe
.ms3-local-test/bin/python -m ms3.qwen_scale --stage features
.ms3-local-test/bin/python -m ms3.qwen_scale_select --stage head-init
.ms3-local-test/bin/python -m ms3.qwen_numeric --stage finetune --train-split train --frozen runtime/ms3/writing9-scale-20261103/selected-head-4096 --output runtime/ms3/writing9-scale-20261103/finetune-4096 --max-steps 32 --timeout-seconds 1800 --adapter-lr .0002 --head-lr .00001
.ms3-local-test/bin/python -m ms3.qwen_scale_select --stage freeze
```

These stages refuse to overwrite existing evidence. Use offline model loading and the documented MPS memory limits. All six retained local runs were later synchronized and verified finished through the W&B API. Actual training and validation charts are captured in the results; displayed server start/runtime may reflect synchronization. Local receipt timings and post-run metadata are labeled explicitly. Do not run `predict` unless both the development spend screen and actual selected encoder fine-tuning pass. `compare` requires the full hash-checked, budget-approved independent Gemini control.
