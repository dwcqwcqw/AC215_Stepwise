# Completed independent comparison: Qwen did not beat Gemini

The final selected Qwen checkpoint has development MAE **1.2470703125**, versus **1.29248046875** for the previous selected 1,024-essay candidate. All four criterion errors improved on the same 256-family development split. This is development evidence, not proof of superiority over Gemini.

| Candidate/checkpoint | Development MAE | Decision |
| --- | ---: | --- |
| Previous selected 1,024-essay candidate | 1.29248 | Historical development reference |
| 4,096-essay frozen Qwen with trained numeric heads | 1.25586 | Warm start |
| Joint adapter/head control, step 16 | **1.24707** | Selected |
| Joint adapter/head control, step 32 | 1.27539 | Rejected; earlier best retained |

The numeric heads were fitted on all 4,096 training essays. The bounded adaptation run made 32 optimizer steps with effective batch 8, using 256 training examples; the saved step-16 checkpoint had seen 128 examples. This is a small encoder-adaptation pilot, not a complete epoch over 4,096 essays. The joint adapter/head control's development improvement over its frozen-head warm start is only 0.00879; it does not isolate the causal benefit of LoRA from updating the numeric head.

| Criterion | Previous selected development MAE | New selected development MAE |
| --- | ---: | ---: |
| TR | 1.20313 | 1.14453 |
| CC | 1.23047 | 1.19922 |
| LR | 1.32031 | 1.23242 |
| GRA | 1.41602 | 1.41211 |

The checkpoint has 61,444 trainable adapter/head parameters. Effective saved q/v adapter deltas are nonzero, the frozen-parameter probes remained unchanged, and checkpoint reload difference was zero. Initial warm-start difference was 0.0000109673, within the registered tolerance. The four development score distributions remain nonconstant; none reaches the 95% dominance rejection threshold.

## Independent test status

The candidate was frozen at **2026-11-02 17:04:17 UTC**, before its one inference on the locked 16 new test families. The unchanged original Gemini assessment completed **16/16 valid outputs** under its 4 USD cap. All final control manifest hashes, candidate identity and the downloaded bundle SHA256 were checked before running the one frozen comparison. The previous 32-family benchmark is not reused as independent confirmation, and its unsuccessful result remains disclosed.

| Metric | Fine-tuned Qwen | Original Gemini/RAG |
| --- | ---: | ---: |
| All-criterion MAE, 16 distinct families | **1.2421875** | **1.21875** |
| TR MAE | 1.15625 | 1.4375 |
| CC MAE | 1.21875 | 1.1875 |
| LR MAE | 1.375 | 1.25 |
| GRA MAE | 1.21875 | 1.0 |
| Valid predictions | 16/16 | 16/16 |

Lower MAE is better. Qwen's mean error was **1.92% higher**. The paired-family improvement 95% interval is **[-0.3203125, 0.265625]**, and 97.5% interval **[-0.359375, 0.3046875]**; both cross zero. LR regressed by 0.125 and GRA by 0.21875, exceeding the registered 0.10 trait guard. The fixed clear-win and deployment quality gates both **failed**. This small result does not establish statistically significant inferiority either.

This evidence does not support the requested superiority claim or a production replacement. Development improvement did not generalize to a win on the fresh pilot. No threshold was relaxed, no samples were removed, and the 16 test cases are now exposed and cannot confirm later tuning. Another 16 previously reserved families remain unpredicted. See [quality-comparison.json](quality-comparison.json), [completed control receipt](baseline-completion.json), and [control audit](control-status.json).

The original assessment sources, full official context, model/fallback, output limit and retries were retained. The final control ledger allowance is **2.2600515 USD**, below its 4 USD cap. This is conservative provider-token accounting, not a final cloud invoice. No pending call remains in the completed control ledger.

The completed evaluation is logged separately as [`n417tar0`](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/n417tar0/overview), with its summary and finished state read back through the API.

![Actual W&B comparison result](wandb-final-comparison.png)

## Official examples: useful warning, not a four-criterion benchmark

Two public [official IELTS examples](https://ielts.org/cdn/computer-delivered-sample-tests-academic-writing/ielts-academic-writing-example-responses-to-parts-1-and-2-with-band-scores-and-examiner-comments.pdf) were checked only after candidate selection, without supplying their known overall marks to the model:

| Official overall band | Qwen TR / CC / LR / GRA estimates | Unrounded four-score mean |
| --- | --- | ---: |
| 5.5 | 5 / 5.5 / 6 / 5.5 | 5.50 |
| 7.5 | 6 / 6.5 / 5.5 / 7 | 6.25 |

These examples do not provide four examiner criterion labels, are publicly available, and may have appeared in pretraining. They cannot establish criterion accuracy or independent generalization. The underestimation of the 7.5 example is a reason to investigate high-band calibration; the exact match on the other example is not evidence of overall calibration. Neither example was used to choose or adjust this checkpoint.

## Monitoring, cost and release status

All six retained local experiment records were synchronized to W&B and read back through its API as **finished**. These include `v84hxbfv` for the expanded head and [`fej4n179`](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fej4n179) for adaptation. Server history contains 32 actual training loss points and three development evaluations. The real charts were opened and captured. [Verified runs](wandb-verified-runs.json) and [runtime annotations](wandb-runtime-annotations.json) retain the verification boundaries.

These are offline local measurements synchronized later, not live cloud-GPU telemetry. W&B's displayed start/runtime can reflect synchronization; the adaptation receipt records **1,019.12 seconds** locally. Run notes now explain this and the bounded 32-step training scope. Per-criterion summary diagnostics are explicitly post-run metadata, not invented per-step histories.

![Actual W&B development curve](wandb-validation-monitoring.png)

The old conditional 2B fallback was not launched because its trigger was false. After the now-completed negative independent comparison, a separate zero-paid-cost development protocol was registered in `ms3/qwen_capacity_development.py`; this does not reopen the old gate or authorize a test/purchase. Its two bounded model download attempts both timed out; no 2B resource probe or supervised training ran. [Capacity check and blockers](../writing9-capacity-development-20261103/README.md) distinguish implemented guards from actual model execution. This round added **0 USD in cloud GPU charges**; the independent Gemini control is paid and capped as stated above. Historical spending is retained. Before starting it, the linked Education billing account showed **16.61 USD** available; the conservative freshness timestamp is 2026-11-03 01:40 UTC. The all-history audit at 02:10 UTC found all 18 GPU jobs terminal in the three used regions. With the full 4 USD new-control cap, 1.50 USD unbilled reserve and 0.50 USD future operating allowance, the pre-control plan retained at least **10.61 USD**. Replacing the full 4 USD cap with the completed 2.2600515 USD allowance gives an estimated 12.34995 USD after those reservations, subject to billing delay; this is not a fresh balance read. The pre-control planned cumulative allowance was **48.83967 USD**; with the final control allowance it is **47.09972 USD**, including the daily reserve and future allowance, not an invoice. No personal billing transfer occurred. See [pre-control-budget-review.json](pre-control-budget-review.json).

The live product is unchanged. The new Qwen/Gemini flow remains behind disabled flags, and failed its current quality prerequisite; actual provider flow and deployment verification have not been performed for this candidate. Local artifact/source checks and unit tests do not substitute for that end-to-end verification.

Machine-readable development metrics, adapter proof and run IDs are in `local-results.json`. Raw essays, raw test predictions and model weights remain private.
