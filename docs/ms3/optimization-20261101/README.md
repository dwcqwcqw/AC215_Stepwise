# MS3 validation monitoring and bounded A/B/C pilot

The historical MS3 training entrypoint and test results remain reproducible. The new experiment uses the original pinned Qwen3.5-0.8B revision and the existing `bel472-kkr/stepwise-ms3` W&B project. This is an exploratory validation experiment. Actual results and the subsequent screened 4B trial are documented in [REPORT.md](REPORT.md); no candidate passed and no new model was deployed.

## Frozen protocol

- Select 512 records from the original isolated 2048-record training subset, with the same deterministic coverage selector and seed 215. Every band observed in each training criterion retains at least `min(8, available)` examples. The 128 validation records are identical for A, B and C.
- The training/validation record digests are pinned in [`optimization.json`](../../../ms3/optimization.json). See [`pilot-data-plan.json`](pilot-data-plan.json) for coverage. No test essay is generated or used for candidate selection.
- Shared settings: BF16 on one A100, rank 8/alpha 16, learning rate 0.00005, warmup 5%, effective batch 8, at most one epoch/64 attempted steps per variant.
- A: q/v adapters and ordinary completion CE. B: change only adapter targeting to `all-linear`. C: keep B and change numeric score token weight from 1 to 5. Numeric weights apply to all four score values; JSON format retains weight 1. This remains categorical CE, not ordinal regression.
- Each variant starts from the same pinned base model with seed reset. Historical FP16/lr=0.0002 results are context, not a clean control for A. A/B isolate coverage, B/C isolate weighting.
- Validation generates batches of 8 with left padding. Every variant first records a serial-versus-batched probe on the first 8 validation rows. Small BF16 argmax differences are recorded, not silently asserted away; all three variants use the same batching protocol. Training remains right-padded with hardware batch 4.

The first serial-validation trial (`79950515567329280`, W&B `6lbssjq3`) was stopped after observing about 65 seconds for the first 32 validation generations. It is excluded from the A/B/C comparison because repeated serial validation would risk the short-run deadline. Its resource usage remains in the next budget preflight. The batched rerun uses a new job and run group; it does not replace historical evidence.

The first batched worker (`2684719950047739904`) completed its generation probe, then failed before training because a new `run.summary.update` call incorrectly supplied keyword arguments. The parent worker uploaded artifacts and exited successfully, but its experiment ledger correctly records A exit code 1 and no B/C runs; platform success must not be mistaken for a completed experiment. The corrected calls now live in `experiment_tracking.py` and are exercised by the real pinned W&B SDK in offline mode, locally and during the build. Its initial GPU probe produced identical serial/batched score objects on 7/8 rows, so batching is explicitly treated as a common evaluation protocol, not claimed to be bit-identical to serial inference.

## Monitoring and model selection

At initialization evaluate the unadapted model and the training-label median baseline on the same validation records. Every 32 steps record teacher-forced loss, generated four-criterion MAE, exact half-band prediction counts, reference-band errors, valid-output rate and equal-family MAE. W&B contains aggregate metrics/tables, not essay text.

For selection, invalid output incurs 9 band points rather than disappearing from the denominator. Any criterion with at least 95% of valid predictions at one score is ineligible for selection; two consecutive checks trigger a collapse alarm and stop that variant. A passing candidate must beat both baselines in selection MAE, have 100% valid outputs, avoid the collapse threshold and avoid worsening any criterion by more than 0.1 versus the unadapted validation baseline. Passing checkpoints have priority over nonpassing checkpoints; within that category choose the lowest selection MAE.

These are predeclared engineering gates, not statistical proof. Results on 128 examples can be noisy, especially in rare bands. The short pilot only decides whether further training merits its cost; a failed gate does not establish that the model cannot improve.

## Budget and artifacts

`launch_optimization.py` requires a recent private billing-view review, paginates jobs in all three previously used regions, rejects any active job and reserves USD13 before launching. Previous resource usage, failed jobs, known Gemini usage and USD10 for other services are included conservatively. The USD13 reservation uses a USD10/node-hour planning allowance, a bounded supervisor and build headroom; it is not the expected charge.

One Spot worker executes A/B/C sequentially: at most 900 seconds per variant, 2700 seconds inside the worker, 3000 seconds platform running timeout, 900 seconds pending allowance, and a 4200-second supervisor deadline. Automatic retries are disabled. If a variant fails or times out, no subsequent variant is launched. These controls bound this experiment; they do not create an account-wide billing cutoff or remove storage/background serving costs.

Existing MS3 resource permissions and the existing Secret Manager W&B credential are reused. No key is put in source, outputs or W&B configuration. Artifacts are saved as create-only snapshots with a final manifest under a new MS3 bucket prefix. No production deployment is part of this pilot.

## Validation before submission

- Original unit suite plus monitoring tests: 210 passed; two additional budget tests passed separately (212 total tests).
- Weighted selected-position loss and all parameter gradients match full causal logits.
- Microbatch accumulated gradients and the actual Transformers Trainer optimizer update match the full weighted objective.
- The pinned tokenizer identifies all four numeric score spans correctly.
- Both weighting configurations encode/collate all 512 training and 128 validation records without exclusion; prompt and padding weights are zero.
- Batched prompt tokens after removing left padding equal serial prompt tokens; the original tokenizer padding setting is restored. A stub generation check verifies that decoded answers are sliced after the padded input width.
- Real W&B 0.31.0 offline integration checks exercise the same summary updates, scalar metrics, all four band-error Tables, and final quality-gate summary used by the GPU job, without credentials or external syncing.
- An additional tiny CPU LoRA Trainer runs the actual `GenerationValidation` class extracted from `optimize.py`, with real offline W&B: it saves the passing step-1 adapter, rejects collapsed later checkpoints, and stops at step 3 after two consecutive collapse checks rather than reaching the planned step 4.

The build repeats the numerical/tokenizer checks inside the pinned cloud image before GPU submission. Private runtime receipts and billed amounts are kept out of Git.

```sh
# Local CPU numerical check, in the pinned ML environment:
python -m ms3.optimization_check

# Cloud Shell, only after immutable build success and the billing review:
python -m ms3.launch_optimization --run stepwise-ms3-opt-UNIQUE \
  --build BUILD_ID --budget-review runtime/ms3/optimization-budget-review.json
```
