# Stepwise MS3 · Matched Qwen and ModernBERT scoring

## Experiment and current status

The task is to estimate the four IELTS Writing Task 2 criterion bands from the question and essay. We test whether a ModernBERT mixture of experts can improve with the same Writing9 training and validation essays used by Qwen. Writing9 site bands are the reference labels. The unit of error is one IELTS band point.

| Candidate | Training | Validation | Held out |
| --- | --- | --- | --- |
| Qwen3.5 0.8B LoRA | Numeric head fitted on 4,096 essays. A 32-step adapter and head run used 256 examples from that split. | 256 essays, selected step 16, validation MAE 1.24707 | The frozen Colab checkpoint scored 72 essays. |
| ModernBERT MoE 460 | New four-expert head and ModernBERT-base encoder trained on 460 unique essays. | The same 256 essays. Selected the head and joint checkpoints by validation error. | The frozen Colab checkpoint scored the same 72 essays. |
| ModernBERT MoE 4096 | Registered Vertex training on the **same 4,096 essays** as Qwen. The head is freshly initialized on the pinned ModernBERT base. | The same **256 essays**, with checkpoint selection before test inference. | Registered for the same **72 essays**. Cloud run pending. |
| Gemini 3.8 Flash | Two fixed baselines, with retrieved rubric excerpts and with the same prompt alone. | Fixed scoring configuration. | Each arm completed 71 of 72 essays. The missing essays differ. |

The historical test locked 72 unique question families with 24 essays in each grammar stratum. The current experiment reuses that cohort as a fixed comparison benchmark. Model training and checkpoint selection use the training and validation splits only. Keep model identities, predictions and reference hashes together. The three trained scorers are compared with both Gemini baselines on the same 70 complete essays. The prior result is an observed Colab result, and the new candidate has no measured MAE yet.

| Historical checkpoint or baseline | Four-criterion MAE | TR | CC | LR | GRA | Low band MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 0.8B LoRA | **1.227** | 1.179 | 1.014 | 1.300 | **1.414** | 1.530 |
| ModernBERT MoE 460 | 1.279 | 1.193 | **0.929** | 1.421 | 1.571 | 1.327 |
| Gemini 3.8 Flash + RAG | 1.400 | 1.236 | 1.107 | 1.407 | 1.850 | **1.054** |
| Gemini 3.8 Flash without RAG | 1.436 | 1.271 | 1.157 | 1.479 | 1.836 | 1.243 |

The observed Qwen advantage over Gemini + RAG was 0.173 bands, with a 95% paired bootstrap interval of [0.014, 0.329]. The MoE 460 grammar advantage over that baseline was 0.279 bands, with a 95% interval of [0.036, 0.521]. The original MoE's overall interval against Gemini + RAG crossed zero. Gemini + RAG led on low reference bands. The full historical table and paired intervals are in the [Colab evidence](historical-colab-results.txt). The aggregate W&B run was verified as finished with 70 matched essays and the new model marked pending. [Historical W&B comparison](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/hist72v1). The recorded Qwen training is in [W&B](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fej4n179) and its [reproduction notes](../writing9-scale-20261103/README.md).

## Reconstruct the same Writing9 records

The [manifests](../../../data/ms3/matched) store ordered IDs, question-family assignments and SHA-256 fingerprints. `ms3.matched_data` downloads the pinned Writing9 revision or reads a supplied local source snapshot. It checks the snapshot hash, reconstructs the original record format and verifies each split digest. It also rejects overlapping training, development and holdout IDs or family keys. Raw essays and trained weights live outside Git.

```sh
python -m ms3.matched_data --output runtime/ms3/matched-train-dev
```

The Qwen fitting and adapter code lives in [qwen_numeric.py](../../../ms3/qwen_numeric.py). The [Colab source cells](../../../ms3/colab) retain the development screening, 460-essay training, historical test inference and chart code. For notebook replay, run those cells in order from the Git checkout. The bootstrap cell reads the versioned manifests. The evaluation cells require the original Qwen checkpoint archive, the frozen Colab outputs and Gemini receipt. The exact historical MoE and Qwen checkpoint hashes are recorded in the evaluation scripts.

## Google Cloud training

The registered recipe uses one T4 on Vertex AI, with a 60-minute job timeout and retries disabled. It uses the existing Stepwise runtime account and W&B secret. Build and training are separate so the job uses an immutable image digest. A fresh cumulative cost review is required before building or submitting.

The MoE takes the mean of the encoder vectors over essay tokens. Four heads each learn weights over four shared experts. Stage one freezes the encoder and fits the head for 12 epochs with AdamW and learning rate 0.001. Stage two starts from the selected head, unfreezes the encoder and trains for three epochs. Learning rates are 0.00001 for the encoder and 0.00008 for the head. The microbatch is four, with effective batch 16 and mixed precision. The weighted smooth-L1 loss emphasizes grammar and reference scores below 7.5.

At each epoch, compute four-criterion MAE, grammar MAE and low- and middle-band MAE on the same 256 validation records. Their mean selects the checkpoint. Log per-criterion and band MAE to W&B. The run verifies that encoder weights changed and records the selected epochs, source hash and checkpoint SHA-256. The job writes its receipt and checkpoint to a unique private Cloud Storage prefix. Test labels are read by the evaluation command after prediction.

```sh
PROJECT=stepwise-ac215-20261010
REGION=us-central1
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched"
gcloud builds submit --project "$PROJECT" --region "$REGION" \
  --config ms3/cloudbuild-matched.yaml --substitutions "_IMAGE=${IMAGE}:$(git rev-parse --short HEAD)" .
# Use the immutable Artifact Registry URI from the completed build.
python -m ms3.launch_matched --name stepwise-ms3-matched-moe-4096 \
  --image "$MATCHED_IMAGE_DIGEST_URI" --budget-review "$MATCHED_BUDGET_REVIEW"
# Once the preflight succeeds, append --submit to launch the registered job.
```

The private cost review provides `project`, `observed_at` (timezone-aware ISO timestamp), `authorized_cap_usd` and `cumulative_gross_with_pending_usd`. The launcher reserves $2 for the bounded training attempt and $1 for ancillary work. These are planning allowances. Recheck the live billing report and existing workloads before reserving funds.

On November 7, 2026, the Google Cloud Billing report grouped by project showed **$50.18** usage for Stepwise over 90 days, before credits and including earlier project activity. The preceding MS3 ledger reserved **$49.85** cumulatively and left **$0.15** against the $50 cap. The project report does not isolate every MS3 charge from earlier work. The existing evidence is insufficient to reserve a new $3 envelope. No new training or release build was submitted.

## Evaluate and publish

Run the new checkpoint against question-and-essay inputs first, then compare using the reference ratings. Supply the two saved Colab prediction JSON files for Qwen and the 460-essay MoE and the archived Gemini receipt. The evaluation verifies all model and cohort fingerprints, checks coverage, computes criterion and score-band MAE, and calculates paired 95% intervals from 20,000 bootstrap samples over the 70 common families. W&B receives aggregate tables and charts.

```sh
python -m ms3.modernbert_moe predict --output "$MATCHED_MODEL_DIR" \
  --predictions "$MATCHED_NEW_PREDICTIONS" --device cuda
python -m ms3.matched_compare --qwen "$MATCHED_QWEN_PREDICTIONS" \
  --original-moe "$MATCHED_OLD_MOE_PREDICTIONS" --new-moe "$MATCHED_NEW_PREDICTIONS" \
  --gemini "$MATCHED_GEMINI_RECEIPT" --new-model "$MATCHED_MODEL_DIR" \
  --output "$MATCHED_COMPARISON" --wandb
```

Update this report and the root README from the measured comparison before selecting a deployment candidate.

## Release and verify the product flow

Select the lowest-MAE trained scorer on the paired cohort. The release check requires complete predictions and a positive lower confidence bound against both Gemini arms. Prepare the exact scored weights, training receipt, and comparison JSON in a private staging directory named `.ms3-matched-serving-model`. For the historical 460-essay checkpoint, translate the original training receipt into the same serving receipt format while preserving the original encoder update and checkpoint evidence. Run `python -m ms3.matched_release .ms3-matched-serving-model` to produce and validate the manifest. Build `ms3/Dockerfile.matched-serving` with the reported `SCORER_FORMAT`, then deploy the resulting digest to a private Cloud Run revision with no traffic.

Start the preview by submitting a user's own essay. Check that the selected trained scorer provides exactly TR, CC, LR and GRA and that Gemini uses those scores, the essay and official rubric excerpts to explain each criterion. After the user chooses a target, Gemini writes a reference essay. The scorer gets only the prompt and essay and independently scores the draft. If a criterion differs from its target by more than half a band, Gemini may revise once using those differences and official rubric evidence. The scorer checks that revision. Verify the displayed essay, scores and feedback all belong to the last checked version.

Verify readiness, returned model identity, both product routes, four score values, rubric citations and the final essay digest in the private preview. Preserve current IAM and record the active revision before switching traffic. Promote only after preview verification, then run a live end-to-end smoke test and record the revision and artifact hashes. Restore the prior traffic allocation if verification fails. The release status for the matched experiment remains pending.
