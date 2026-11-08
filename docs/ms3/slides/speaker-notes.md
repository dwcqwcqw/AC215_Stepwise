# Stepwise MS3 speaker notes

## 1. Stepwise

Introduce Stepwise and state the comparison question. Source https://harvard-iacs.github.io/2026-AC215/milestone3/. Suggested time 45 seconds.

## 2. The learner workflow

MS2 shipped the rubric-grounded writing coach. MS3 adds a trained scorer and integrates it into the same workflow. The target band goes to the writer. The scorer receives question and essay. Source README.md and shared/qwen_flow.py. Suggested time 65 seconds.

## 3. Training and held-out data

Writing9 site ratings are the reference labels. The matched experiment uses a pinned snapshot and keeps question families disjoint across training, validation and test. Two Gemini arms missed different essays, giving 70 complete matched cases. Source data/ms3/matched and docs/ms3/matched-cloud/README.md. Suggested time 80 seconds.

## 4. Qwen checkpoint selection

Qwen fits the numeric head on the full training pool and adapts the last attention query and value projections using rank-eight LoRA on a subset. W&B recorded 32 loss updates and three validation measurements. The selected step is 16. Source https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fej4n179 and docs/ms3/writing9-scale-20261103/wandb-fej4n179-history-check.json. Suggested time 90 seconds.

## 5. ModernBERT MoE checkpoint selection

The Vertex job used a single T4. The first 12 epochs train the expert head with the encoder frozen. The next three jointly update encoder and head. The selection metric averages overall, grammar, low-band and middle-band MAE. Joint epoch 2 minimized that metric. Source https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o and docs/ms3/matched-cloud/moe-4096-validation-history.json. Suggested time 105 seconds.

## 6. Blind evaluation

Mean absolute error is in IELTS band points. The paired comparison uses the same 70 essays for every system. Compared with Gemini plus RAG, the overall gain is 0.321 bands with a paired 95% bootstrap interval of 0.173 to 0.466. Source docs/ms3/matched-cloud/final-matched-comparison.json. Suggested time 90 seconds.

## 7. Grammar and low-band results

MoE reduces grammar MAE from 1.850 to 1.129 compared with Gemini plus RAG. The advantage reverses for criterion reference scores at or below 5.5. Qwen leads on coherence and cohesion. Report these differences rather than presenting a universal winner. Source docs/ms3/matched-cloud/final-matched-comparison.json. Suggested time 110 seconds.

## 8. Vertex AI workflow

The completed Qwen Vertex Pipeline invokes a Custom Training task. Its container verifies source and splits, adapts the model, scores frozen examples and publishes artifacts. The selected MoE and its paired blind inference used separate Vertex Custom Jobs. Source ms3/pipeline.py and docs/ms3/matched-cloud/operations.md. Suggested time 80 seconds.

## 9. Public scoring and deployment

The public Vercel gateway invokes the private Cloud Run service. The release verifier checked a no-traffic preview and the promoted public flow. The scorer returns four bands and the checkpoint fingerprint. Source docs/ms3/matched-cloud/serving-release.json and docs/ms3/matched-cloud/evidence/production-scoring-smoke.json. Suggested time 90 seconds.

## 10. Production monitoring

Show the API response and copy its X-Request-ID. In Cloud Logging select the Stepwise project and us-east4 log bucket view, then filter the structured event by ID. Cloud Run Metrics shows request rates, failures and latency. Vercel Runtime Logs covers gateway failures. Source README.md and shared/monitoring.py. Suggested time 80 seconds.

## 11. Evaluation limits and team discussion

The benchmark measures agreement with Writing9 site ratings on a stratified sample. Examiner-reviewed labels and additional low-band examples would test generalization. Be ready to explain any part of the data, training, pipeline, API, monitoring and evaluation. Source README.md and https://harvard-iacs.github.io/2026-AC215/milestone3/. Suggested time 65 seconds.
