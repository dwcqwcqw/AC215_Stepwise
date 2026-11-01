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

Worker deadline 1,050 seconds; child at most 900 seconds with upload reserve; training deadline 780 seconds; platform timeout 1,200 seconds; no retries. Pending jobs are canceled after 600 seconds. Artifacts include actual predictions, fit results, adapter parameter changes, configuration, worker receipt and final SHA-256 manifest. A child exception/timeout causes a failed worker after artifact upload. No further job is automatic without another resource/budget reconciliation.

Results will be appended after actual execution and artifact verification. W&B group: `ms3-criterion-pilot-20261102`.

The first submitted job (`4622745533444784128`, source `9324300`) failed before importing the training module. Python's child `-m` search preferred the original image working directory over the new `PYTHONPATH`; the previous mocked bootstrap test did not exercise that subprocess resolution. The fix explicitly sets the actual training child working directory to the verified overlay root and adds a real subprocess regression check. The failed resource interval remains in every subsequent budget reconciliation. The corrected run has suffix `-r2`; this is one deliberate retry after identifying and testing the cause, not an automatic retry loop. See [startup-failure.json](startup-failure.json).

## Local numeric-head contingency

The general pretrained `answerdotai/ModernBERT-base`, pinned at `8949b909ec900327062f0ebf497f51aef5e6f0c8`, was evaluated locally with a trained four-output Ridge head. Third-party IELTS-finetuned weights were not used, because their Writing9 training records could overlap our held-out data. The encoder remained frozen. All original questions/essays were preserved; mean pooling covers essay tokens contextualized with the question, with no silent truncation.

Three training-family CV choices (alpha 10/100/1000, fold-specific StandardScaler) selected alpha 1000. The frozen encoder/head scored **1.4365234375** on the unchanged 128-example development set, versus training median 1.484375. This is a development improvement; no Gemini comparison or examiner-accuracy claim follows from it. Feature extraction and fitting completed in 297.19 seconds on local MPS, without new cloud or API spend. See [encoder-frozen.json](encoder-frozen.json).

A bounded local encoder fine-tuning follow-up is registered: initialize the four numeric heads from that exact fitted Ridge/StandardScaler, then train the general encoder and heads with equally weighted numeric MSE. FP32/eager MPS, physical batch 2 / accumulation 4, encoder/head learning rates 1e-5/1e-4, 10% warmup, weight decay 0.01, seed 215, at most 128 optimizer steps and 1,800 seconds. Evaluate the same development set every 16 steps, stop after two non-improving checks, and save the best eligible checkpoint. Do not use the new 29-example test to select it. A full initial baseline equality check and safe checkpoint reload check are required. Numerical fixture checks already confirm the neural head reproduces the sklearn scaler/Ridge (maximum difference 4.77e-7), finite gradients and exact safe-tensor roundtrip; these fixture checks do not establish essay accuracy.

This is an additional local experiment, not another cloud GPU job. W&B will first record it offline without putting its API key on the local machine; sync remains to be completed through the authorized cloud environment. No independent human four-trait ratings have been acquired.

The CPU TF-IDF candidate, fixed by training-only CV, was also evaluated once against the existing Gemini predictions on the historical 96-example benchmark: **1.44921875 vs Gemini 1.4231770833**. It did not win. No extra API calls were needed. The benchmark had already been examined in earlier project work, so this is not a fresh independent test. See [cpu-historical-test.json](cpu-historical-test.json).

For a prospective check, 29 essays from 10 question families outside *all* historical development families and training families were locked before observing model predictions. Their targets remain site labels. See [prospective-test-plan.json](prospective-test-plan.json); evaluate only after a candidate and common-example Gemini protocol are frozen.
