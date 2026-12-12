# Completed 32-family pilot: no clear Gemini win

The selected Qwen checkpoint and the separately selected research control both improved the mean error against Writing9 site labels. Neither met the registered clear-win criteria. The new Qwen was not deployed, and the established production service was retained.

| System | Test MAE | Reduction versus Gemini | 95% paired interval for MAE improvement |
| --- | ---: | ---: | --- |
| Existing Gemini + official RAG | 1.37109 | — | — |
| Selected fine-tuned Qwen | 1.32031 | 3.70% | -0.16016 to 0.26563 |
| ModernBERT / text research control | 1.23438 | 9.97% | -0.10547 to 0.37500 |

All systems were evaluated on the same 32 distinct prompt families with complete valid outputs. Qwen's stricter 97.5% interval also crosses zero (-0.19141 to 0.29688). Its CC error increased by 0.125, exceeding the allowed 0.10 regression. The research control's absolute gain, 0.13672, is below 0.15; its unrounded relative gain is below 10%, and its interval crosses zero.

The comparison preserves the deployed Gemini model/fallback, full mandatory official rubric context, thinking level, output limit and original format/transport retries. Qwen emits half-band research estimates; the original Gemini criterion scores use whole bands. This compares the actual systems rather than isolating an architectural or LoRA effect.

## What the training controls established

| Qwen development candidate | Best validation MAE | Selected encoder update? |
| --- | ---: | --- |
| Frozen base, training-CV-selected numeric heads | 1.29297 | No |
| Single-alpha warm-start LoRA | 1.30420 | Yes, step 16 |
| Equivalent selected-head warm-start LoRA, low rate | 1.29297 | No, step 0 retained |
| Equivalent selected-head LoRA, adapter rate 2e-4 | 1.29248 | Yes, step 32 |

The final candidate was frozen before its one held-out inference. Its 61,444 trainable parameters include the last full-attention block's rank-8 q/v adapters and the numeric head. Saved-checkpoint effective adapter deltas, frozen-base probes and checkpoint reload checks passed. However, its development gain over the frozen head is only 0.00049 band points, so the experiment does not establish a meaningful benefit from LoRA itself.

The three adapter trials each used at most 32 optimizer steps with effective batch 8. They are bounded adaptation controls, not complete multi-epoch training over every essay. The scoring heads were fitted on all 1,024 pilot training essays.

## Data and cost boundaries

These are noisy Writing9 website scores, not certified examiner marks. The source has no LR/GRA labels below 4. The diverse pilot is deliberately balanced across available score bands, question types, topics and lengths; it does not represent natural traffic prevalence or prove examiner accuracy.

The completed Gemini control retained every failed/unknown attempt reservation and cost 7.514112 USD in charged allowance under its 8 USD cap. New model experiments used local MPS, with no new cloud GPU jobs. Budget figures are conservative allowances, not invoices. W&B records for the new Qwen runs are retained offline pending restoration of the locked browser's authorized Cloud Shell session.

The gated product code has unit and frontend checks, but a new-model real-provider end-to-end deployment was deliberately not performed after the quality gate failed. Existing deployment evidence is separate from this new-model evidence.

## Next registered round

The next round expands supervision to the existing 4,096-family training set and retains the same development split and scoring architecture. It uses a new, locked 16-family subset drawn from the 32 previously unpredicted held-out families. No previous test errors are used to select individual cases or tune a trait-specific feature. A fresh paid control requires a meaningful development gain and a new balance review that preserves the cumulative 50 USD cap and daily operating funds.
