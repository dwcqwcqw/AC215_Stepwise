# Small criterion-conditioned iteration

The user requested continued small-batch iteration toward outperforming Gemini, with a cumulative USD50 cap across both education and personal accounts. A target improvement is not guaranteed, and failed trials will be retained. No account migration or production deployment is part of this experiment.

Completed local preparation:

- Train-family 3-fold CV selected a TF-IDF + four-output Ridge baseline on 512 isolated training essays. Historical 128-example development MAE was 1.500 versus median 1.484375. No test or paid API calls were made for that baseline.
- All 2,560 criterion encodings of the frozen 512/128 examples fit within 1,536 tokens (maximum 859). Inputs are invariant to targets and completion masks align with the score target.
- Actual pinned Qwen3.5-0.8B, FP32 on MPS: three gradient steps changed 24 adapter tensors, kept the frozen base unchanged, and passed exact adapter save/load plus identical-logit comparison. The initial default SDPA evaluation aborted on MPS grouped-query attention; explicit eager attention passed. The diagnostic uses one training example, not a 16-example fit or an accuracy measurement.
- 21 focused unit checks passed, including actually executing the embedded source-overlay bootstrap, digest rejection and launching a real child from an old-package working directory. The private repository is not fetched anonymously: the fixed source is embedded without GitHub credentials. Local check dependencies are separate from the unchanged cloud image.

Registered cloud pilot:

1. Same pinned 0.8B and frozen data provenance; one named criterion per input and one score JSON per output. Four requests are combined for each essay. Every inference uses serial generation and eager attention.
2. 16 distinct training-label vectors: all-linear rank-16 LoRA, LR 3e-4, at most 128 steps. Check generated training scores every 32 steps; require at least 14/16 essays to have all four errors at most 0.5. A failed fit prevents expansion. This is an intentional memorization diagnostic, not a generalization claim.
3. If the diagnostic passes, remove its adapter completely. Start a fresh rank-8 q/v LoRA, LR 5e-5, on 64 essays / 256 conditional rows. Physical batch 2, accumulation 4, at most 32 steps. Generated validation on the same 32 development essays before training and at steps 16/32. Existing MAE gates plus reference-aware cross-trait alarms determine eligibility; retain all results. Do not call 256 condition rows 256 independent essays.
4. No original 96-example test or new prospective test is used for selecting this checkpoint. Only after a candidate is frozen may a common-example Gemini comparison be run. Different sample sets are not directly comparable. All current references remain unverified site labels; no human gold has been acquired.

One Spot A100 worker reuses successful immutable build `5efdf9af-a6ff-4c0d-ba16-229c9396e528`. Three pinned, SHA-256 checked source modules overlay the old image at runtime; no image rebuild. Runtime-only W&B secret, existing scoped service identity and output bucket are reused. No new IAM or credential creation.

Fresh reconciliation found 16 historical jobs terminal, including the actual 4B job. Their conservative compute allowance is USD19.33284482. With known API allowance USD5.66651925 and USD10 other-service reserve, prior allowance is USD34.99936407. Reserve USD4 for this bounded job and USD2 for initial API comparisons, planned cumulative allowance at most approximately USD41. This is not an invoice; credits do not reset the cumulative cap. The launcher rechecks all jobs and the reviewed envelope before submission.

Worker deadline 1,050 seconds; child at most 900 seconds with upload reserve; training deadline 780 seconds; platform timeout 1,200 seconds; no explicit application retry loop. Platform logs from the first failed job nevertheless showed more than one container attempt, so verify all attempts in the cost ledger. Pending jobs are canceled after 600 seconds. Artifacts include actual predictions, fit results, adapter parameter changes, configuration, worker receipt and final SHA-256 manifest. A child exception/timeout causes a failed worker after artifact upload. No further job is automatic without another resource/budget reconciliation.

Results will be appended after actual execution and artifact verification. W&B group: `ms3-criterion-pilot-20261102`.

The first submitted job (`4622745533444784128`, source `9324300`) failed before importing the training module. Python's child `-m` search preferred the original image working directory over the new `PYTHONPATH`; the previous mocked bootstrap test did not exercise that subprocess resolution. The fix explicitly sets the actual training child working directory to the verified overlay root and adds a real subprocess regression check. The failed resource interval remains in every subsequent budget reconciliation. The corrected run has suffix `-r2`; this is one deliberate retry after identifying and testing the cause, not an automatic retry loop. See [startup-failure.json](startup-failure.json).

## Local numeric-head contingency

The general pretrained `answerdotai/ModernBERT-base`, pinned at `8949b909ec900327062f0ebf497f51aef5e6f0c8`, was evaluated locally with a trained four-output Ridge head. Third-party IELTS-finetuned weights were not used, because their Writing9 training records could overlap our held-out data. The encoder remained frozen. All original questions/essays were preserved; mean pooling covers essay tokens contextualized with the question, with no silent truncation.

Three training-family CV choices (alpha 10/100/1000, fold-specific StandardScaler) selected alpha 1000. The frozen encoder/head scored **1.4365234375** on the unchanged 128-example development set, versus training median 1.484375. This is a development improvement; no Gemini comparison or examiner-accuracy claim follows from it. Feature extraction and fitting completed in 297.19 seconds on local MPS, without new cloud or API spend. See [encoder-frozen.json](encoder-frozen.json).

A bounded local encoder fine-tuning follow-up is registered: initialize the four numeric heads from that exact fitted Ridge/StandardScaler, then train the general encoder and heads with equally weighted numeric MSE. FP32/eager MPS, physical batch 2 / accumulation 4, encoder/head learning rates 1e-5/1e-4, 10% warmup, weight decay 0.01, seed 215, at most 128 optimizer steps and 1,800 seconds. Evaluate the same development set every 16 steps, stop after two non-improving checks, and save the best eligible checkpoint. Do not use the new 29-example test to select it. A full initial baseline equality check and safe checkpoint reload check are required. Numerical fixture checks already confirm the neural head reproduces the sklearn scaler/Ridge (maximum difference 4.77e-7), finite gradients and exact safe-tensor roundtrip; these fixture checks do not establish essay accuracy.

The first local training attempt (`hcci2pkj`) reproduced the initial validation MAE exactly and logged at least 12 actual optimizer steps, then exceeded the enabled MPS memory limit before a post-training validation. It is retained as a failed run. The corrected local attempt uses microbatch 1 / accumulation 8 (same effective batch), SDPA, fixed padding buckets that retain complete inputs, and cache release. The memory guard remains enabled; no high-watermark protection is disabled. Attention/padding can cause tiny numerical changes, so the complete warm-start raw scores are checked against the frozen head within 2e-4 and its actual initial baseline is recorded. No score improvement is claimed from the failed attempt. See [local-training-failures.json](local-training-failures.json).

The SDPA local attempt (`60ckr5aq`) produced nonfinite evaluation outputs on MPS. An insufficient comparison guard did not reject NaN before several training steps; the run was manually stopped and quarantined, with no eligible quality result. Explicit finite-score checks are now required at rounding, warm-start and reload boundaries, and full completion is required for eligibility. The next local attempt restores eager attention while retaining microbatch 1, fixed buckets, cache release and the enabled memory guard. These local compatibility failures incur no new cloud fees and are retained in the failure record.

This is an additional local experiment, not another cloud GPU job. W&B will first record it offline without putting its API key on the local machine; sync remains to be completed through the authorized cloud environment. No independent human four-trait ratings have been acquired.

The CPU TF-IDF candidate, fixed by training-only CV, was also evaluated once against the existing Gemini predictions on the historical 96-example benchmark: **1.44921875 vs Gemini 1.4231770833**. It did not win. No extra API calls were needed. The benchmark had already been examined in earlier project work, so this is not a fresh independent test. See [cpu-historical-test.json](cpu-historical-test.json).

For a prospective check, 29 essays from 10 question families outside *all* historical development families and training families were locked before observing model predictions. Their targets remain site labels. See [prospective-test-plan.json](prospective-test-plan.json); evaluate only after a candidate and common-example Gemini protocol are frozen.

A further CPU-only mixture reproduced the two base models' fixed-alpha training-family OOF predictions and selected four mixture weights exclusively from those training predictions, before evaluating development. The encoder weights are TR 0.75, CC 0, LR 1, GRA 1; the complement uses the text-feature model. Development MAE is **1.3876953125**, an improvement of 0.0966796875 over the training median. That falls slightly short of the proposed 0.10 continuation margin. This is a mixture of trained heads with a frozen encoder, not end-to-end encoder fine-tuning. See [stacked-baseline.json](stacked-baseline.json).

## Completed local follow-up and fixed-candidate comparison

The corrected eager-attention run `61wit2ju` completed 32 optimizer steps and stopped after two non-improving development checks. MAE was 1.4365234375 initially, 1.498046875 at step 16 and 1.6875 at step 32. The selected best checkpoint was **step 0**. Full initial predictions matched the fitted frozen head within 4.15e-5, and checkpoint reload was exact. This is a completed negative fine-tuning result, not a fine-tuned improvement. See [encoder-finetune-r3.json](encoder-finetune-r3.json). The two failed local attempts remain recorded separately.

The numeric mixture was selected on development, then its component files, weights and source were fingerprinted **before** test inference or loading the cached Gemini outputs. No further candidate selection is allowed from the following comparisons. See [stack-candidate-freeze.json](stack-candidate-freeze.json).

| Historical 96 essays / 12 families | Fixed numeric mixture | Cached Gemini + RAG |
| --- | ---: | ---: |
| Record-weighted four-trait MAE | 1.37760417 | 1.42317708 |
| Equal-family MAE | 1.39332108 | 1.14159518 |
| TR MAE | 1.27083333 | 1.30729167 |
| CC MAE | 1.10416667 | 1.21875000 |
| LR MAE | 1.33854167 | 1.36458333 |
| GRA MAE | 1.79687500 | 1.80208333 |

All 96 IDs and four reference scores match, all predictions are valid, and training/test families are disjoint. The record-weighted advantage is **0.04557292 band points**. A paired whole-family bootstrap (20,000 draws, seed 215) gives an improvement interval of **[-0.32236842, 0.13851971]**. Equal-family weighting favors Gemini. The historical benchmark was already inspected in earlier project work. These results do **not** establish stable superiority, independent examiner accuracy, or a successful end-to-end fine-tuning improvement. The trained numeric heads have a small historical record-weighted advantage only. See [stack-historical-test.json](stack-historical-test.json).

The same frozen candidate was evaluated once on the previously locked **29 essays / 10 new families**, obtaining MAE **1.49137931**. Those IDs have zero overlap with the cached 96 Gemini outputs. No new Gemini outputs have been requested for these 29, so this is not yet a prospective Gemini comparison. The new set must not be used to select another candidate. See [stack-prospective-test.json](stack-prospective-test.json).

These local experiments and comparisons added **zero cloud compute charges and zero paid API calls**. W&B offline logs are retained under the original project/entity, including failed attempts and numeric-stack run `asnk6hxr`; online sync is pending. The Mac is currently locked, preventing recovery of the authorized Cloud Shell/W&B session. The corrected cloud pilot `6166776518191087616` has bounded worker/platform/supervisor deadlines, but its final state and artifacts have not yet been re-verified. No additional paid job will be started until that state, all attempts and the cumulative budget are reconciled. The latest reviewed envelope, including the earlier failed startup and reservations, is approximately USD41.09; this is an allowance calculation, **not an invoice**. The cumulative USD50 cap applies across accounts and is not reset by migration. No account migration or deployment occurred.

Validation: 27 focused unit tests passed, including finite-value guards, source-overlay child execution, budget gates and paired-comparison direction. Actual encoder extraction, training, warm-start and checkpoint reload were executed locally. Cloud completion and online W&B sync remain unverified while locked.
