# Local scale experiment completed; independent comparison pending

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

The candidate was frozen at **2026-11-02 17:04:17 UTC**, before its one inference on the locked 16 new test families. Prediction integrity and completeness are recorded in `inference-receipt.json`; test errors have not been read. The original 32-family benchmark is not reused as independent confirmation, and its unsuccessful result remains disclosed.

The new 16-row Gemini control has **not** started. The private control snapshot preserves the original assessment sources, full official context, model/fallback, output limit and retry behavior. Its prepared wrapper adds a fresh-account funding check, a 4 USD per-control cap, per-attempt checks and private progress checkpoints. It refuses to run without real, current budget evidence. It has not been exercised against the real provider.

The clear-win thresholds remain unchanged. There is no new Gemini comparison result and no production deployment authorization triggered by quality yet.

## Official examples: useful warning, not a four-criterion benchmark

Two public [official IELTS examples](https://ielts.org/cdn/computer-delivered-sample-tests-academic-writing/ielts-academic-writing-example-responses-to-parts-1-and-2-with-band-scores-and-examiner-comments.pdf) were checked only after candidate selection, without supplying their known overall marks to the model:

| Official overall band | Qwen TR / CC / LR / GRA estimates | Unrounded four-score mean |
| --- | --- | ---: |
| 5.5 | 5 / 5.5 / 6 / 5.5 | 5.50 |
| 7.5 | 6 / 6.5 / 5.5 / 7 | 6.25 |

These examples do not provide four examiner criterion labels, are publicly available, and may have appeared in pretraining. They cannot establish criterion accuracy or independent generalization. The underestimation of the 7.5 example is a reason to investigate high-band calibration; the exact match on the other example is not evidence of overall calibration. Neither example was used to choose or adjust this checkpoint.

## Monitoring, cost and release status

W&B records are retained offline: `v84hxbfv` for the expanded head and `fej4n179` for adaptation. New-run online synchronization is pending; an offline run ID is not proof of an updated online dashboard. The conditional 2B fallback was not launched because the registered scale screen passed with an actual selected encoder update.

This local round added **0 USD in cloud GPU or paid model API charges**. It does not reset previous spending. The Mac remains locked, so the old credit snapshot cannot serve as a current balance review. A new paid control requires verified available credits, unbilled-cost allowances and historical jobs, retaining the cumulative 50 USD limit and at least 10 USD of daily operating funds.

The live product is unchanged. The new Qwen/Gemini flow remains behind disabled flags, with provider and deployment verification pending actual quality and budget eligibility. Local artifact/source checks and unit tests do not substitute for that end-to-end verification.

Machine-readable development metrics, adapter proof and run IDs are in `local-results.json`. Raw essays, raw test predictions and model weights remain private.
