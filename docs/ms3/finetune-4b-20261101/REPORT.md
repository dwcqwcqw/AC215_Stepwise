# Actual Qwen3.5-4B fine-tuning result

The larger model was actually adapted for all 64 optimizer/scheduler steps. It did not produce a useful improvement in this pilot. Its best observed checkpoint (step 32, MAE 1.76953125) improved on its own unadapted baseline by only 0.00390625 band points (0.22%). Continuing to step 64 increased MAE to 1.884765625. Neither checkpoint passed the registered quality gate.

## Same validation examples

All entries below use the same 128 validation records from 16 question families, disjoint from the 512 training records' families. MAE is the mean absolute error across the four IELTS traits; lower is better. References are the existing Writing9 labels, not verified examiner ratings.

| Model / checkpoint | Validation MAE |
|---|---:|
| Training-set median scores (TR 6, CC 6, LR 6, GRA 7) | **1.484375** |
| Previously trained 0.8B, variant A, step 64 | 1.611328125 |
| Unadapted 0.8B | 1.6640625 |
| Unadapted 4B | 1.7734375 |
| Trained 4B, step 32 (best observed) | 1.76953125 |
| Trained 4B, step 64 | 1.884765625 |

The 4B step-32 checkpoint also trails the previous 0.8B all-linear variant B at step 64 (1.765625); that 0.8B checkpoint was itself ineligible because of near-constant predictions. This is not evidence that 0.8B is universally better. Model size, learning rate, LoRA module selection and physical batch differ across some comparisons; there is one seed and a short training run.

| 4B state | TR MAE | CC MAE | LR MAE | GRA MAE |
|---|---:|---:|---:|---:|
| Unadapted | 1.6171875 | 1.3359375 | 1.7734375 | 2.3671875 |
| Step 32 | 1.640625 | 1.3984375 | 1.8125 | 2.2265625 |
| Step 64 | 1.6796875 | 1.5 | 2.03125 | 2.328125 |

Step 32 failed to beat both the unadapted and median baselines. Step 64 additionally regressed on CC and LR by more than the allowed 0.1 relative to the unadapted model. All 128 outputs parsed at both checkpoints. A diagnostic adapter was saved at step 32, but no checkpoint qualifies for promotion.

## What the monitoring revealed

The original LR/GRA-all-4 pattern did not recur: at step 64 their largest single-score shares were 75%, below the registered 95% alarm. However, a separate post-hoc check found that **127/128 essays received identical scores across all four traits** at step 64, compared with 43/128 before adaptation and 75/128 at step 32. Scores also concentrated around 6. This exposes a limitation of per-trait distribution alarms: they can miss the loss of distinctions between traits. It is a warning sign, not a retrospectively changed gate or proof of a specific cause.

Teacher-forced validation token loss reached 0.2882201 while actual generated scoring error worsened. Token prediction loss therefore cannot substitute for scoring validation. More epochs or a larger model alone are not supported by these results. Possible causes include noisy references, limited supervision, the objective and optimization settings; this experiment cannot isolate which dominates.

The next useful work is to obtain independently rated IELTS four-trait examples, audit disagreements and add a cross-trait diagnostic alongside per-trait MAE/distributions before another training round. A smaller, stable LoRA setup and a validation-selected training duration can then be tested. No further paid run was started.

## Execution and verification

- Source/config commit `553bd82`; unchanged training implementation from `7535b3b`, using the immutable image of successful build `5efdf9af-a6ff-4c0d-ba16-229c9396e528`.
- Pinned `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. All-linear rank-8/alpha-16 LoRA covered 32 decoder layers with 16,232,448 trainable parameters. Ordinary CE, BF16, learning rate 1e-5, physical batch 2 / accumulation 4, one epoch, generated validation at steps 32 and 64. The preliminary baseline spending screen was disabled so adaptation actually ran.
- One A100 40GB. Training plus validation: 1,067.78 seconds; complete variant subprocess: 1,229.62 seconds. Peak allocated GPU memory: 10,588,446,720 bytes. Attempted steps and scheduler steps both 64; child exit code 0; W&B state Finished. No collapse stop was triggered.
- Job `projects/238092527041/locations/us-central1/customJobs/7780965140882522112`. The final cloud manifest and completed worker receipt were retrieved. The Google Cloud console remained on a loading screen during final platform-status verification, so a terminal Vertex badge is **not** claimed. The job was submitted with a 3,000-second platform timeout, 2,700-second worker deadline and no automatic retries.
- All 13 selected JSON objects were downloaded and SHA-256 verified against the final manifest. `ms3.compare_finetune` independently aligned every prediction ID/reference with frozen validation data and reproduced baseline, medians, checkpoint metrics and quality gates exactly. Raw essay files were not included in the report.
- 216 unit checks passed before launch, including executing the embedded-config bootstrap with a simulated worker. The actual post-run comparison passed separately. Frozen training/validation record hashes are recorded in [results.json](results.json).
- Generation uses the same batch-8 protocol for baseline and checkpoints. The unadapted serial/batch probe matched only 6/8 score objects; these results do not establish equivalence to serial production inference.
- Fresh preflight allowance: prior USD31.5549 plus USD13 reserved for this run = **USD44.5549**, below the cumulative USD50 limit. This is a conservative planning allowance, **not an actual invoice or an account-wide billing cap**. No subsequent paid experiment was launched.

The original 96-example test was not used for selecting this checkpoint. Its earlier Gemini/RAG numbers must not be compared as if they were measured on these same 128 examples. Repeated validation selection and unverified site labels prevent claims of independent accuracy or examiner agreement. No production deployment occurred.

[W&B run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fov2p93k/overview) · [recomputed results](results.json) · [worker receipt](worker-receipt.json) · [download verification](download-verification.json)

![W&B completed run and final metrics](wandb-final.png)
