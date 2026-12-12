# MS3 optimization: actual A/B/C results

All three 0.8B variants completed, and none passed the registered validation gates. No new model was deployed. This compares the same 128 Writing9-labelled validation essays, not the original 96-example test or official examiner accuracy.

Validation examples: 128; represented families: 16. The unadapted predictions are identical across all three runs. All prediction IDs and reference labels were aligned and the recorded metrics/gates were recomputed from the actual generated predictions.

| Model / checkpoint | Macro MAE | TR | CC | LR | GRA | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Training median (6/6/6/7) | 1.4844 | 1.3125 | 1.0625 | 1.5625 | 2.0000 | Baseline |
| Unadapted Qwen3.5-0.8B | 1.6641 | 1.6797 | 1.2734 | 1.7344 | 1.9688 | Baseline |
| A at step 64 | 1.6113 | 1.5078 | 1.3594 | 1.6328 | 1.9453 | Rejected: does not beat median |
| B at step 64 | 1.7656 | 1.2656 | 1.0156 | 2.0938 | 2.6875 | Rejected: collapsed; no eligible adapter selected |
| C at step 64 | 1.7891 | 1.2812 | 1.0469 | 2.1094 | 2.7188 | Rejected: collapsed; no eligible adapter selected |

![Generated validation error and collapse monitoring](ablation-results.png)

A improves on its unadapted baseline by 0.0527 band points but remains 0.1270 worse than simply predicting the training medians. B/C worsen LR/GRA and have 98–99% of final predictions at one score. Their step-64 values above are diagnostic final checkpoints, not selected adapters. The two consecutive-collapse alarms occur at step 64, which is also the planned final step; this real run does not demonstrate saved training steps. The separate actual-Trainer CPU test demonstrates stopping before the planned end.

Adding adapter coverage alone (A→B) and then score-token weighting (B→C) did not improve this pilot. C has a different token-loss objective, so its lower/higher token loss is not a cross-variant quality comparison. One seed, a short run and a small validation set cannot establish why the labels or model behave this way.

## Reproducibility and artifacts

- Actual training source: `bc1432dbbf62ed707f2cf2727c23ff192e65a873`, immutable image and job details in [execution-verified.json](execution-verified.json).
- [Recalculated metrics](results.json), [comparison implementation](../../../ms3/compare_optimization.py), and frozen protocol in [README.md](README.md).
- All 35 exported JSON objects were checked against their final manifest SHA-256 values. The exact downloaded package is retained privately under ignored `runtime/ms3/ablation-results.tar.gz`; package SHA-256 is `e9c2231421d0bbc11df33a82e21457a83463babcbee3dbbdf4e5f0c4aabdd987`. Raw essays and credentials are absent from the public metrics report.
- Previous aborted/failed attempts are retained separately and counted in the budget. Platform success was checked against all three child exit codes and completed receipts. No original test generations were made.

## W&B runs

- [A: {'target_modules': ['q_proj', 'v_proj'], 'score_weight': 1} ](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/0of7r4wx)
- [B: {'target_modules': 'all-linear', 'score_weight': 1} ](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/ttxr2nbd)
- [C: {'target_modules': 'all-linear', 'score_weight': 5} ](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/j3a542s3)

[Group workspace](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/groups/ms3-optimization-20261101-batched-v2/workspace).

## Next authorized experiment and data constraint

The user retained the IELTS four-criterion task and authorized a stronger base model. A separately budgeted Qwen3.5-4B trial uses a conservative baseline screen before any adaptation; see [capacity-protocol.md](capacity-protocol.md). It is not a model-size-only causal experiment because its learning rate and physical microbatch also differ. Its result must be reported separately from this fixed A/B/C study.

No replacement corpus with usable human IELTS four-trait labels has passed our availability/compatibility checks. [Dataset audit](dataset-audit/README.md) records why each candidate was excluded or quarantined. A private blind 64-response review packet has been prepared, without site/model scores, but contains no human ratings yet. No rating service or annotator has been contacted.

After the A/B/C task ended, conservative prior spend/resource allowances totalled USD31.0494, including known previous usage and a USD10 allowance for other services. Reserving USD13 for the bounded 4B experiment gives USD44.0494, below the user-authorized USD50 limit. This is resource planning, not the final invoice or a project-wide billing cutoff. No new paid job is launched while a prior custom job is active.


## 4B baseline screen outcome

The 4B task completed as a baseline-only screen: no adapter training was started (`train/global_step=0`). Its 128 generated validation outputs were valid, with MAE **1.7734** (TR 1.6172, CC 1.3359, LR 1.7734, GRA 2.3672), versus **1.4844** for the training median. The gap exceeds the predeclared 0.1 spending screen, so the worker stopped before adaptation. This does not establish that a trained 4B model could never improve, or that its human scoring quality is worse; it is a budget decision against the current third-party labels.

[W&B 4B run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/m684cclk), [observed result](capacity-result.json), and [visible W&B summary export](capacity-wandb-summary.json). The 4B serial/batched probe matched on 6/8 rows, so single-example serving would require its own evaluation. No 4B adapter or service was deployed. All seven selected worker JSON objects were downloaded through the authenticated storage object interface and checked against their final manifest SHA-256 values. The actual prediction IDs/reference labels, all metrics, training medians and the spending-screen reason were then independently recomputed and matched the receipt. See [capacity-download-verification.json](capacity-download-verification.json) and [capacity-worker-receipt.json](capacity-worker-receipt.json).

The current evidence supports stopping additional blind training on these labels. Preserve the four-criterion task, obtain usable human-rated IELTS samples or complete an expert blind review, and then reevaluate the base model and training objective against that benchmark. The private 64-response packet is ready for that review but remains unlabelled.
