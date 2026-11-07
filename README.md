# Stepwise: IELTS Writing Task 2 scoring, feedback, and revision

Stepwise starts with a learner’s own essay. The MS3 experiment asks whether a small model trained for IELTS can estimate four criterion scores more accurately than Gemini 3.8 Flash, both with and without retrieval from the official IELTS rubric. We first adapted Qwen, then trained a ModernBERT mixture-of-experts (MoE) scorer on the same dataset and evaluated their frozen checkpoints on the same held-out essays. The 4,096-essay MoE had the lowest overall error: **1.079** band points versus **1.400** for Gemini + RAG and **1.436** for Gemini without RAG. Its scores drive the new feedback and revision flow; Gemini writes the feedback and reference essays.

[Open Stepwise](https://stepwise-one.vercel.app) · [Detailed methods and cloud receipts](docs/ms3/matched-cloud/README.md) · [W&B training](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [W&B evaluation](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/m4096b72)

## 1. Data and split sizes

The source is a [pinned Writing9 snapshot](data/ms3/matched/source-lock.json). Each eligible essay has its question, essay text, and four Writing9 site scores: **TR** (Task Response), **CC** (Coherence and Cohesion), **LR** (Lexical Resource), and **GRA** (Grammatical Range and Accuracy). We exclude the synthetic Band 9 split because it lacks the four criterion labels. Versioned manifests pin record IDs, question families, and hashes. No essay ID or registered question family crosses the training, validation, and held-out splits.

| Stage | Number of essays | What the data was used for |
| --- | ---: | --- |
| Train Qwen and the larger MoE | 4,096 | Both use the same Writing9 essay IDs. Qwen fits a numeric head over all 4,096 before adapting the last attention layer on a 256-essay subset. The larger MoE uses all 4,096 in both training stages. |
| Validate checkpoints | 256 | Shared development essays for model selection. The same essays were not counted as test results. |
| Lock and score the blind set | 72 | One essay per distinct question family; 24 per predefined grammar stratum. Each trained scorer returned all 72 scores. |
| Compare all four scorers | 70 | Each Gemini arm returned 71 results and missed a different essay. We use only essays with complete scores from all four systems. |

The paired comparison therefore includes **280 criterion scores per model**. The same prompt and essay are used for every system. Reference scores are unavailable to the models during inference. The two Gemini arms use the same fixed scoring configuration; the RAG arm additionally receives retrieved official rubric evidence. Writing9 labels are site ratings and were not independently verified by IELTS examiners.

## 2. Training and checkpoint selection

**Qwen3.5 0.8B LoRA.** We fit a four-score numeric head from pooled essay and final-token features on 4,096 essays. We then adapted the last full-attention query and value projections using rank-8 LoRA (alpha 16), with an effective batch size of 8, adapter learning rate 0.0002, and head learning rate 0.00001. The adapter run was capped at 32 steps on a 256-essay subset of the training data. Step **16** was selected by validation MAE (**1.247**). The frozen checkpoint was replayed for this comparison and reproduced the saved aggregate to the reported precision. [Training recipe and provenance](docs/ms3/writing9-scale-20261103/README.md) · [Qwen training code](ms3/qwen_numeric.py).

**ModernBERT MoE.** We trained a fresh head from the pinned `answerdotai/ModernBERT-base`, without importing an existing IELTS scoring head. The encoder reads the question and essay as a text pair. We mean-pool the contextual vectors for essay tokens. Each criterion learns its own mixture of four shared experts and predicts one half-band score.

| Training phase | Data | Configuration | Selected checkpoint |
| --- | --- | --- | --- |
| 1. Freeze encoder and train head | 4,096 training / 256 validation | 12 epochs, AdamW, head learning rate 0.001 | Head epoch 12 |
| 2. Unfreeze encoder and train jointly | Same 4,096 / 256 | 3 epochs, encoder learning rate 0.00001, head learning rate 0.00008, microbatch 4, effective batch 16, mixed precision | Joint epoch 2 |

Weighted Smooth L1 loss gives grammar 1.5× weight and increases weights by 1.25× on criterion references below 7.5. At each epoch, we measured validation error overall, by criterion, and by band. The selection metric is the mean of overall, grammar, low-band, and middle-band MAE. We kept the checkpoint with the lowest value of that metric. Joint epoch 3 had slightly lower overall MAE; epoch 2 won on the registered selection metric. The [Vertex training job](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8973786822949732352?project=stepwise-ac215-20261010) completed all 15 epochs in 16 minutes and 6 seconds and verified that the encoder weights changed. A [separate Vertex job](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8737207105024425984?project=stepwise-ac215-20261010) then scored the held-out essays with the frozen checkpoint.

| Selected checkpoint | Overall MAE | TR | CC | LR | GRA | Low | Middle | High | Selection metric |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head epoch 12 | 1.249 | 1.160 | 1.285 | 1.203 | 1.348 | 1.161 | **0.705** | 1.926 | 1.115 |
| Joint epoch 2 | **1.149** | **1.129** | **1.277** | **0.998** | **1.193** | **1.141** | 0.752 | **1.583** | **1.059** |

![Validation curves across 12 head epochs and three joint epochs](docs/ms3/matched-cloud/moe-4096-validation-curves.png)

*Figure 1. Validation error across both training phases, measured on the same 256 essays. Fine-tuning improved overall and grammar MAE at the selected checkpoint; middle-band MAE increased.* [Epoch data](docs/ms3/matched-cloud/moe-4096-validation-history.json) · [Training receipt](docs/ms3/matched-cloud/moe-4096-training-receipt.json) · [MoE training code](ms3/modernbert_moe.py).

## 3. Blind evaluation on 72 registered essays

MAE is the mean absolute difference between predicted and Writing9 reference bands. The overall value averages error across all four criteria. Lower is better. Every number in the table uses the same **70 complete essays**.

| Model | Overall MAE ↓ | TR ↓ | CC ↓ | LR ↓ | GRA ↓ | Low ≤5.5 ↓ | Middle 6–7 ↓ | High ≥7.5 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ModernBERT MoE** | **1.079** | **1.086** | 1.100 | **1.000** | **1.129** | 1.203 | **0.682** | **1.690** |
| Qwen3.5 0.8B LoRA | 1.227 | 1.179 | 1.014 | 1.300 | 1.414 | 1.530 | 0.702 | 1.793 |
| Gemini 3.8 Flash + RAG | 1.400 | 1.236 | 1.107 | 1.407 | 1.850 | **1.054** | 0.971 | 2.897 |
| Gemini 3.8 Flash without RAG | 1.436 | 1.271 | 1.157 | 1.479 | 1.836 | 1.243 | 0.988 | 2.707 |

![Overall scoring error on the same 70 essays](docs/ms3/matched-cloud/matched-blind-overall.png)

*Figure 2. The 4,096-essay MoE reduced overall MAE by 23.0% versus Gemini + RAG and 24.9% versus Gemini without RAG.*

![Four separate panels for TR, CC, LR, and GRA](docs/ms3/matched-cloud/matched-blind-criteria.png)

*Figure 3. The MoE had the lowest error for Task Response, Lexical Resource and Grammar. Qwen remained better for Coherence and Cohesion.*

![Model errors for low, middle and high reference scores](docs/ms3/matched-cloud/matched-blind-bands.png)

*Figure 4. The 280 reference ratings comprise 101 low, 121 middle and 58 high ratings. These are criterion counts, not essay counts. The larger MoE led in the middle and high groups, while Gemini + RAG remained best in the low group. High-band errors remain large even for the best model.*

| Baseline compared with MoE | Overall MAE reduction (95% CI) | Grammar MAE reduction (95% CI) |
| --- | ---: | ---: |
| Qwen3.5 0.8B LoRA | 0.148 [0.036, 0.263] | 0.286 [0.100, 0.479] |
| Gemini 3.8 Flash + RAG | 0.321 [0.173, 0.466] | 0.721 [0.450, 0.986] |
| Gemini 3.8 Flash without RAG | 0.357 [0.221, 0.491] | 0.707 [0.450, 0.950] |

![Paired MAE reductions with 95% bootstrap confidence intervals](docs/ms3/matched-cloud/matched-blind-intervals.png)

*Figure 5. Positive values favor the larger MoE. Intervals use 20,000 paired bootstrap resamples of the 70 common question families.*

The selected MoE beat both Gemini configurations on Writing9 label agreement overall and in grammar on this cohort. The new MoE’s lead over Gemini + RAG is **0.321 bands overall** and **0.721 in grammar**; it trails by **0.149 bands** in the low group. RAG improved Gemini’s overall point estimate by 0.036, but that paired interval crosses zero. The larger MoE is our candidate for numeric scoring because it leads on the registered overall metric and both paired Gemini comparisons clear zero.

These results measure agreement with third-party labels on a stratified sample. The benchmark has 70 complete essays, was reused across development rounds, and cannot establish generalization to independently examiner-rated essays. The two fine-tuned scorers share a data split, but the adaptation schedules differ, so this is a comparison of the trained systems. The results also do not measure the quality of Gemini’s feedback or the improvement in a learner’s next essay. [Complete scores, coverage and interval estimates](docs/ms3/matched-cloud/final-matched-comparison.json).

## 4. From the learner’s essay to the checked reference essay

1. **Score the original essay.** The selected MoE assigns TR, CC, LR and GRA from the prompt and essay. The app displays the four scores and their rounded average as a practice estimate.
2. **Explain those scores.** Gemini sees the original essay, the four fixed scores and excerpts from the official rubric. It writes feedback, quotes the essay, gives concrete revision examples and cites the rubric. It does not change the MoE scores.
3. **Write for a target band.** After the learner chooses a target, Gemini writes a reference essay based on their position and ideas. MoE independently scores the new draft from its prompt and text, without seeing the target.
4. **Revise if needed, then check again.** If any criterion misses its target profile by more than half a band, Gemini can revise once using the score differences and official guidance. MoE scores the revised essay independently. The app presents the final checked text and corresponding feedback and scores. The requested target is shown separately from the final estimate.

```mermaid
flowchart LR
  A[Original essay] --> B[ModernBERT MoE: four criterion scores]
  A --> C[Gemini: rubric-based feedback]
  B --> C
  C --> D[Learner selects target band]
  D --> E[Gemini: reference essay]
  E --> F[MoE: independent four-score check]
  F -->|Gap exceeds half a band| G[Gemini: one revision]
  G --> H[MoE: independent final check]
  H --> I[Show final essay, scores and feedback]
  F -->|Within tolerance| I
```

### Serving and rollout

**Live as of 07 November 2026 at 23:06 UTC+8.** Cloud Run revision `stepwise-api-00066-qih` receives **100%** of production traffic. The image contains the exact checkpoint used for the blind benchmark. The previous revision, `stepwise-api-00063-hay`, is retained for rollback.

The revision passed the complete flow on its private preview before promotion. We repeated the check from the public gateway with the [repository’s demonstration essay](data/ms3/demo-request.json) and a requested Band 9.0. Gemini used the official rubric and preserved the original four MoE scores in feedback. It wrote and revised the reference essay using the gaps from the first MoE check. The final 315-word essay had a different text fingerprint from the first draft. A separate request containing only the question and final essay reproduced all four final scores.

| Production smoke test | TR | CC | LR | GRA |
| --- | ---: | ---: | ---: | ---: |
| Learner’s original essay | 5.0 | 6.0 | 7.5 | 7.0 |
| Gemini’s first draft, checked by MoE | 7.5 | 8.5 | 7.5 | 7.0 |
| Gemini’s revision, independently checked by MoE | 7.0 | 8.5 | 8.0 | 7.0 |

Gemini 3.8 Flash wrote both reference drafts and explained the final draft. The original essay feedback used the configured Gemini 3.5 Flash fallback. The smoke test verifies the workflow and score provenance. It does not show that the revision met Band 9.0 or improved every criterion. [Production evidence, including request IDs and checkpoint fingerprint](docs/ms3/matched-cloud/serving-release.json) · [Rollout verifier](ms3/verify_moe_release.py).

Vercel hosts the interface and same-origin gateway. A short-lived, project-scoped identity invokes the private Cloud Run API. The API runs the fixed MoE checkpoint and uses the official IELTS index of 359 chunks and Google Vertex AI for writing. The front end identifies the scorer from the response and distinguishes the independent MoE scores from Gemini’s writing.

## 5. Reproduce the experiment

- [Reconstruct the pinned dataset and splits](docs/ms3/matched-cloud/README.md#reconstruct-the-same-writing9-records).
- [Run Vertex training and inspect W&B validation](docs/ms3/matched-cloud/README.md#google-cloud-training).
- [Score the frozen holdout and reproduce the paired analysis](docs/ms3/matched-cloud/README.md#evaluate-and-publish).
- [Prepare the serving manifest and validate the release](docs/ms3/matched-cloud/README.md#release-and-verify-the-product-flow).
- Rebuild the overall, criterion, band and interval figures: `uv run --with matplotlib python -m ms3.plot_matched_report`. Raw Writing9 essays, model weights and credentials are outside Git.
- Run the local app with `make run` after [configuration](docs/setup.md). Use `make test` to run the repository’s tests. The [official data sources](docs/data.md) and [application design](docs/application.md) explain the rubric index and gateway.

Earlier training and deployment results are preserved in the [original milestone report](docs/ms3/report.md), the [Writing9 follow-up](docs/ms3/writing9-diverse-20261102/results.md), and the [Milestone 2 branch](https://github.com/dwcqwcqw/AC215_Stepwise/tree/milestone2). They used different evaluation cohorts and should not be combined with the paired results above.

AC215 · Bei Li, Ernest Ferdian, Dimitris Pipinis, and Xiahui Huang
