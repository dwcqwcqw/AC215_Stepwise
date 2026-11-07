# Stepwise MS3 · Matched Qwen and ModernBERT scoring

## Experiment and current status

The task is to estimate the four IELTS Writing Task 2 criterion bands from the question and essay. We test whether a ModernBERT mixture of experts can improve with the same Writing9 training and validation essays used by Qwen. Writing9 site bands are the reference labels. The unit of error is one IELTS band point.

| Candidate | Training | Validation | Held out |
| --- | --- | --- | --- |
| Qwen3.5 0.8B LoRA | Numeric head fitted on 4,096 essays. A 32-step adapter and head run used 256 examples from that split. | 256 essays, selected step 16, validation MAE 1.24707 | The frozen Colab checkpoint scored 72 essays. |
| ModernBERT MoE 460 | New four-expert head and ModernBERT-base encoder trained on 460 unique essays. | The same 256 essays. Selected the head and joint checkpoints by validation error. | The frozen Colab checkpoint scored the same 72 essays. |
| ModernBERT MoE 4096 | Registered Vertex training on the **same 4,096 essays** as Qwen. The head is freshly initialized on the pinned ModernBERT base. | The same **256 essays**, with checkpoint selection before test inference. | The frozen Vertex checkpoint scored all **72 essays**. |
| Gemini 3.8 Flash | Two fixed baselines, with retrieved rubric excerpts and with the same prompt alone. | Fixed scoring configuration. | Each arm completed 71 of 72 essays. The missing essays differ. |

The historical test locked 72 unique question families with 24 essays in each grammar stratum. The current experiment reuses that cohort as a fixed comparison benchmark. Model training and checkpoint selection use the training and validation splits only. Keep model identities, predictions and reference hashes together. The three trained scorers are compared with both Gemini baselines on the same 70 complete essays. All three trained scorers returned 72 scores. Each Gemini arm returned 71, with different missing essays. The table uses the resulting common set.

| Scorer | Four-criterion MAE | TR | CC | LR | GRA | Low | Mid | High |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5 0.8B LoRA | 1.227 | 1.179 | 1.014 | 1.300 | 1.414 | 1.530 | 0.702 | 1.793 |
| ModernBERT MoE (460) | 1.279 | 1.193 | 0.929 | 1.421 | 1.571 | 1.327 | 0.702 | 2.397 |
| **ModernBERT MoE (4,096)** | 1.079 | 1.086 | 1.100 | 1.000 | 1.129 | 1.203 | 0.682 | 1.690 |
| Gemini 3.8 Flash + RAG | 1.400 | 1.236 | 1.107 | 1.407 | 1.850 | 1.054 | 0.971 | 2.897 |
| Gemini 3.8 Flash without RAG | 1.436 | 1.271 | 1.157 | 1.479 | 1.836 | 1.243 | 0.988 | 2.707 |

The 4,096-essay MoE was closest to Writing9 overall. Its mean error fell by **0.148 bands** versus Qwen (95% paired bootstrap CI **[0.036, 0.263]**), by **0.321** versus Gemini + RAG (**[0.173, 0.466]**), and by **0.357** versus Gemini without RAG (**[0.221, 0.491]**). Its grammar error was 1.129, compared with 1.414 for Qwen and 1.850 for Gemini + RAG. The original 460-essay MoE had the lowest coherence error (0.929), and Gemini + RAG remained best on low-band scores (1.054).

The new MoE and Qwen point estimates use per-essay scores, and both Gemini arms use their archived per-essay results. The historical 460-essay MoE row uses the saved Colab aggregate on these same 70 essays. New paired intervals involving that arm are unavailable. Qwen was replayed from its frozen checkpoint and reproduced the historical aggregates to the reported precision. Bands are grouped by reference criterion score: low ≤5.5, middle 6–7, and high ≥7.5. There are 101 low, 121 middle and 58 high criterion ratings.

![Overall MAE for the five matched systems](matched-blind-overall.png)

![Matched blind MAE by model and criterion](matched-blind-criteria.png)

![Blind MAE by reference band](matched-blind-bands.png)

![Paired overall and grammar MAE reductions with 95% intervals](matched-blind-intervals.png)

[Final comparison and bootstrap intervals](final-matched-comparison.json) · [W&B final evaluation](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/m4096b72) · [Historical Colab evidence](historical-colab-results.txt) · [Vertex blind inference](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8737207105024425984?project=stepwise-ac215-20261010) · [Qwen reproduction notes](../writing9-scale-20261103/README.md).

## Reconstruct the same Writing9 records

The [manifests](../../../data/ms3/matched) store ordered IDs, question-family assignments and SHA-256 fingerprints. `ms3.matched_data` downloads the pinned Writing9 revision or reads a supplied local source snapshot. It checks the snapshot hash, reconstructs the original record format and verifies each split digest. It also rejects overlapping training, development and holdout IDs or family keys. Raw essays and trained weights live outside Git.

```sh
python -m ms3.matched_data --output runtime/ms3/matched-train-dev
```

The Qwen fitting and adapter code lives in [qwen_numeric.py](../../../ms3/qwen_numeric.py). The [Colab source cells](../../../ms3/colab) retain the development screening, 460-essay training, historical test inference and chart code. For notebook replay, run those cells in order from the Git checkout. The bootstrap cell reads the versioned manifests. The evaluation cells require the original Qwen checkpoint archive, the frozen Colab outputs and Gemini receipt. The exact historical MoE and Qwen checkpoint hashes are recorded in the evaluation scripts.

## Google Cloud training

The registered recipe uses one T4 on Vertex AI, with a 60-minute job timeout and retries disabled. It uses the existing Stepwise runtime account and W&B secret. Build and training are separate so the job uses an immutable image digest.

The MoE takes the mean of the encoder vectors over essay tokens. Four heads each learn weights over four shared experts. Stage one freezes the encoder and fits the head for 12 epochs with AdamW and learning rate 0.001. Stage two starts from the selected head, unfreezes the encoder and trains for three epochs. Learning rates are 0.00001 for the encoder and 0.00008 for the head. The microbatch is four, with effective batch 16 and mixed precision. The weighted smooth-L1 loss emphasizes grammar and reference scores below 7.5.

At each epoch, compute four-criterion MAE, grammar MAE and low- and middle-band MAE on the same 256 validation records. Their mean selects the checkpoint. Log per-criterion and band MAE to W&B. The run verifies that encoder weights changed and records the selected epochs, source hash and checkpoint SHA-256. The job writes its receipt and checkpoint to a unique private Cloud Storage prefix. Test labels are read by the evaluation command after prediction.

### Observed validation results

The Vertex run completed in 16 minutes 6 seconds from the reported start to end. All 12 head epochs and all 3 joint epochs finished. The verification receipt confirms an encoder update and records the SHA-256 of the frozen checkpoint.

| Phase and selected epoch | Four-criterion MAE | Grammar MAE | Low band MAE | Middle band MAE | Selection metric |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen encoder, epoch 12 | 1.249 | 1.348 | 1.161 | 0.705 | 1.115 |
| Encoder and head, epoch 2 | **1.149** | **1.193** | **1.141** | 0.752 | **1.059** |

The selected joint checkpoint reduced validation grammar error by 0.154 bands and four-criterion MAE by 0.100. Middle-band error increased by 0.048. Joint epoch 3 had slightly lower four-criterion MAE (1.147), but epoch 2 had the lowest registered selection metric and was frozen before blind inference.

![Validation curves for the two ModernBERT training phases](moe-4096-validation-curves.png)

[W&B training run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [Training receipt](moe-4096-training-receipt.json) · [Epoch history](moe-4096-validation-history.json)

[Vertex training job](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8973786822949732352?project=stepwise-ac215-20261010) · [Cloud Build](https://console.cloud.google.com/cloud-build/builds;region=us-central1/b6107c55-d51d-48a3-bd16-4c545446814e?project=stepwise-ac215-20261010).

```sh
PROJECT=stepwise-ac215-20261010
REGION=us-central1
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/stepwise/ms3-matched"
gcloud builds submit . --project "$PROJECT" --region "$REGION" \
  --config ms3/cloudbuild-matched.yaml --substitutions "_IMAGE=${IMAGE}:$(git rev-parse --short HEAD)" \
  --service-account="projects/${PROJECT}/serviceAccounts/stepwise-build@${PROJECT}.iam.gserviceaccount.com" \
  --gcs-source-staging-dir="gs://${PROJECT}_cloudbuild/source"
# Use the immutable Artifact Registry URI from the completed build.
python -m ms3.launch_matched --help
```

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

For this run, the 460-essay row was recovered as an aggregate. Use `python -m ms3.matched_compare_archived --help` to reproduce the published comparison from the Vertex prediction receipt, Qwen replay and historical results.

## Release and verify the product flow

Select the lowest-MAE trained scorer on the paired cohort. The release check requires complete predictions and a positive lower confidence bound against both Gemini arms. Prepare the exact scored weights, training receipt, and comparison JSON in a private staging directory named `.ms3-matched-serving-model`. For the historical 460-essay checkpoint, translate the original training receipt into the same serving receipt format while preserving the original encoder update and checkpoint evidence. Run `python -m ms3.matched_release .ms3-matched-serving-model` to produce and validate the manifest. Build `ms3/Dockerfile.matched-serving` with the reported `SCORER_FORMAT`, then deploy the resulting digest to a private Cloud Run revision with no traffic.

Start the preview by submitting a user's own essay. Check that the selected trained scorer provides exactly TR, CC, LR and GRA and that Gemini uses those scores, the essay and official rubric excerpts to explain each criterion. After the user chooses a target, Gemini writes a reference essay. The scorer gets only the prompt and essay and independently scores the draft. If a criterion differs from its target by more than half a band, Gemini may revise once using those differences and official rubric evidence. The scorer checks that revision. Verify the displayed essay, scores and feedback all belong to the last checked version.

Verify readiness, returned model identity, both product routes, four score values, rubric citations and the final essay digest in the private preview. Preserve current IAM and record the active revision before switching traffic. Promote only after preview verification, then run a live end-to-end smoke test and record the revision and artifact hashes. Restore the prior traffic allocation if verification fails. The 4,096-essay MoE cleared both matched Gemini comparisons and is the selected deployment candidate. The live release is verified separately from offline scoring.
