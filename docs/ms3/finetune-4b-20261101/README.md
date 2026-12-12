# Actual 4B fine-tuning follow-up

Actual adaptation is complete: 64 steps, child exit code 0, W&B Finished. Best observed MAE was 1.76953125 at step 32; final MAE was 1.884765625. Neither passed the quality gate. See [REPORT.md](REPORT.md) for the verified results and limitations.

The earlier 4B experiment stopped after evaluating its unadapted baseline. It provides no measurement of 4B fine-tuning. The user clarified that the question is whether a larger model improves **after adaptation**, so this follow-up removes that preliminary spending screen and actually trains the model. Final model-selection gates remain in place.

## Registered protocol

- Same pinned Qwen3.5-4B model, original repository, existing W&B project and scoring prompt. Same 512 training and 128 validation records as the previous experiments, verified by the same record digests and band-coverage selector.
- One all-linear LoRA adaptation: rank 8/alpha 16, ordinary completion CE, BF16, learning rate 0.00001, warmup 10%, physical batch 2 with accumulation 4, one epoch/64 attempted steps. Generated validation at steps 32 and 64, with batch 8 and the same serial/batched probe.
- An unadapted MAE worse than the median does **not** stop training. Actual checkpoint validity, per-criterion MAE, prediction distributions, collapse alarms and quality gates are still recorded. A collapsed adapter is ineligible for selection.
- Primary comparison: trained 4B versus its own unadapted predictions on identical examples. Also report the training-median and previous trained 0.8B results on the same validation set. Learning rate and physical microbatch differ from the 0.8B experiments, so a cross-model difference is not solely attributable to size.
- Existing immutable image from successful build `5efdf9af-a6ff-4c0d-ba16-229c9396e528` is reused. Training implementation remains at source `7535b3b`. The versioned JSON config is embedded in the job request through a tested temporary-config bootstrap; no new image build is required.
- Fresh live job/resource reconciliation and a USD13 reservation are required before submission, with cumulative planning allowance at most USD50. One Spot A100 worker, no automatic retries, one subprocess capped at 2400 seconds, worker at 2700 seconds, platform at 3000 seconds. Existing scoped permissions and runtime W&B credential are reused.

## Interpretation

This measures agreement with the existing Writing9 labels. It is exploratory model selection on a repeatedly used validation set, not an independent test or evidence of examiner accuracy. The original 96-example test is not used for choosing a checkpoint. No ELLIPSE labels, new teacher labels, human ratings or production deployment are introduced by this experiment.

See [plan.json](plan.json) for frozen input checks, [finetune-4b.json](../../../ms3/finetune-4b.json) for the config and [unit-tests.txt](unit-tests.txt) for 216 passing tests, including execution of the actual config bootstrap with a simulated worker.
