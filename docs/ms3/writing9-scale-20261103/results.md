# Local scale experiment completed; independent control started, final retrieval pending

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

The candidate was frozen at **2026-11-02 17:04:17 UTC**, before its one inference on the locked 16 new test families. Prediction integrity and completeness are recorded in `inference-receipt.json`; test errors have not been read, and the one registered comparison has not run. The original 32-family benchmark is not reused as independent confirmation, and its unsuccessful result remains disclosed.

The new 16-row Gemini control **was started** after a real billing and historical-job audit. Its original assessment sources, full official context, model/fallback, output limit and retries are unchanged. The last successful remote poll confirmed **14/16 completed, all 14 valid**, with **2.2827975 USD** in charged allowance including any pending reservation. This is neither the final run cost nor a cloud invoice. The new-control cap remains **4 USD**.

Cloud Shell then lost its browser connection, reported temporary service unavailability, and its page reload failed with `ERR_TUNNEL_CONNECTION_FAILED`. The Cloud Storage console also failed to load. The current remote process and final two outputs are therefore **unverified**. Each completed record was checkpointed to the existing private bucket. Recovery must inspect the original process/ledger and saved outputs; it must never resubmit the start command or reset paid history. See [control-status.json](control-status.json).

The clear-win thresholds remain unchanged. Incomplete outputs are not a win. No new Gemini superiority result or production quality authorization has been established.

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

The conditional 2B fallback was not launched because the registered scale screen passed with an actual selected encoder update. This round added **0 USD in cloud GPU charges**; the independent Gemini control is paid and capped as stated above. Historical spending is retained. Before starting it, the linked Education billing account showed **16.61 USD** available; the conservative freshness timestamp is 2026-11-03 01:40 UTC. The all-history audit at 02:10 UTC found all 18 GPU jobs terminal in the three used regions. With the full 4 USD new-control cap, 1.50 USD unbilled reserve and 0.50 USD future operating allowance, at least **10.61 USD** was retained. The planned cumulative allowance is **48.83967 USD**, not an invoice. No personal billing transfer occurred. See [pre-control-budget-review.json](pre-control-budget-review.json).

The live product is unchanged. The new Qwen/Gemini flow remains behind disabled flags, with provider and deployment verification pending actual quality and budget eligibility. Local artifact/source checks and unit tests do not substitute for that end-to-end verification.

Machine-readable development metrics, adapter proof and run IDs are in `local-results.json`. Raw essays, raw test predictions and model weights remain private.
