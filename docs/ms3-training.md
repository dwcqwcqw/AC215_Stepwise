# MS3 training: essay data, LoRA fine-tuning and Vertex AI

MS3 adds a **trained scorer**: Qwen3-4B with LoRA and a four-output regression head that predicts the four
criterion scores (TR, CC, LR, GRA) from the question and essay. The overall band is the half-up mean of the four
rounded scores, as in the app. Feedback text and model essays stay with Gemini.

Two new containers follow the MS2 pattern (Dockerfile + `pyproject.toml` + `uv.lock`, packages from the lock):

| Container | Job |
|---|---|
| `services/essays` | download the pinned dataset, check its SHA-256 (fail fast), audit, clean, split by question |
| `services/train` | LoRA fine-tuning, evaluation on the frozen test split, W&B logging, adapter and results output |

Both are in `compose.yaml` under the `ms3` profile, so `make run` / `scripts\run.cmd` are unchanged.

## 1. Essay data

Source: `data/ms3/sources.lock.json` (Hugging Face `chillies/ielts-writing-task2-essays`, revision `fa42fa7`,
8,049 essays, card licence CC BY 4.0). `training_approved` is `false` until the team confirms reuse rights;
training still runs but records its results as provisional.

```bash
docker compose --profile ms3 run --rm essays
```

Writes to `runtime/data/ms3/processed/`: `train.jsonl`, `val.jsonl`, `test.jsonl`, `audit.json`, `manifest.json`
(copy in `runtime/artifacts/ms3_data_quality.json`).

**Audit (raw data, 8,049 essays):**

| Finding | Count | Handling |
|---|---|---|
| criterion scores in half bands (official criterion scores are whole bands) | 821 rows (TR 816, CC 16) | removed (set `MS3_DROP_HALF_BANDS=0` to keep) |
| overall band different from the half-up mean of the four criteria | 847 | the overall label is recalculated from the criteria |
| duplicate essays after normalising case and punctuation | 7 (6 after the rule above) | duplicates removed |
| distinct question texts (normalised) | 1,328 | users typed the prompts, so one prompt has many variants (typos, small rewordings) |
| prompt families | 140 by character overlap, 135 after meaning-based merges, 130 after the reviewed merge (the dataset card lists 128 prompts) | split by prompt family |
| criterion columns | `task_achievement_band` is the Task 1 name | mapped to TR (all essays answer Task 2 questions) |
| score range | criteria mostly 4-9; bands 0-3 almost absent | the model cannot learn the lowest bands |

**Prompt families.** Grouping identical texts only is not enough: with that rule, 636 of the 722 test essays had a
variant of their prompt in training. Question texts are therefore grouped into families by the Jaccard overlap of
their character 4-grams (spaces removed), which tolerates typos; texts with overlap >= 0.5 are linked, and linked
texts form one family. 0.5 was chosen by inspecting the data: at 0.45 different prompts start to chain together
(e.g. a social-networking prompt with a "society is based on rules and laws" prompt). Set
`MS3_QUESTION_SIMILARITY` to change it (`0` groups identical texts only).

Character overlap misses rewordings of one prompt. Two further steps follow:

1. **Meaning.** One wording per family (its most common) is embedded with `BAAI/bge-small-en-v1.5`, the model of
   the MS2 rubric index, and families with cosine similarity >= 0.91 are merged. On this data the five merged pairs
   score 0.927-0.956 and the most similar pair of different prompts 0.898. 140 -> 135 families. Set
   `MS3_MEANING_SIMILARITY` to change it (`0` skips the step). The model is cached in `runtime/model-cache`.
2. **Reviewed merges.** `data/ms3/prompt_merges.json` lists groups of prompts that must stay together although
   no threshold separates them cleanly: six History prompts on schools teaching practical skills versus traditional
   subjects (similarity 0.84-0.90; a lower threshold would also merge different prompts). 135 -> 130 families. The
   container stops if a listed text is no longer in the data.

`manifest.json` records each step: method, threshold, embedding weights SHA-256, merged pairs and family counts.
The decisions (about 135 distinct prompts, grouped into 130 for the split; the six History prompts; the rare
prompts) are in [ms3-prompt-families.md](ms3-prompt-families.md).

**Split:** whole prompt families, ordered by a seeded hash (seed 215), test and validation filled first to 10% each;
families with more than 2% of all essays always go to training so one prompt cannot dominate evaluation.
Result: train 5,778 essays (74 prompt families), validation 722 (36), test 722 (20); no family in two splits, so the
test essays answer prompts the model never saw in training. `manifest.json` records the SHA-256 of each split file and
a `split_snapshot` ID, carried into every training run.

## 2. Local smoke test (CPU)

```bash
docker compose --profile ms3 run --rm train
```

Uses `services/train/configs/smoke.yaml`: Qwen3-0.6B, 16 training essays, 2 steps. It proves the code path
(data, model, LoRA, training, evaluation, outputs), not model quality. Outputs go to
`runtime/data/ms3/models/<run>/`: `adapter/` (LoRA weights and regression head), `results.json`,
`test_predictions.jsonl`.

## 3. Experiment tracking (W&B)

Create a W&B account (free academic plan) and a project `stepwise-ms3`. Locally, put the key in `.env`
(Git-ignored), never in a committed file:

```
WANDB_API_KEY=...
WANDB_MODE=online
WANDB_ENTITY=<team name>
```

Each run logs its config, `config_sha`, `source_snapshot`, `split_snapshot`, `training_approved`, training
curves, test metrics for the model and for the train-mean baseline, and the adapter as a model artifact.

## 4. Serverless training on Vertex AI

Windows: use `gcloud.cmd`. Replace `<PROJECT>`, `<REGION>` (e.g. `us-central1`), `<BUCKET>`, `<TAG>`.

1. **Once per project:** enable the APIs, create the bucket, the image repository, the training service account
   and the W&B secret; request quota for one NVIDIA L4 for custom training in the region.
   ```bash
   gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com storage.googleapis.com
   gcloud storage buckets create gs://<BUCKET> --location=<REGION> --uniform-bucket-level-access
   gcloud artifacts repositories create stepwise --repository-format=docker --location=<REGION>
   gcloud iam service-accounts create stepwise-train
   gcloud storage buckets add-iam-policy-binding gs://<BUCKET> --member=serviceAccount:stepwise-train@<PROJECT>.iam.gserviceaccount.com --role=roles/storage.objectAdmin
   gcloud secrets create wandb-api-key --data-file=-      # paste the key, then Ctrl+D (Ctrl+Z, Enter on Windows)
   gcloud secrets add-iam-policy-binding wandb-api-key --member=serviceAccount:stepwise-train@<PROJECT>.iam.gserviceaccount.com --role=roles/secretmanager.secretAccessor
   ```
2. **Upload the splits:**
   ```bash
   gcloud storage cp runtime/data/ms3/processed/*.jsonl runtime/data/ms3/processed/manifest.json gs://<BUCKET>/ms3/processed/
   ```
3. **Build and store the image** (in Google Cloud):
   ```bash
   gcloud builds submit . --config=deploy/vertex/cloudbuild-train.yaml --substitutions=_IMAGE=<REGION>-docker.pkg.dev/<PROJECT>/stepwise/train:<TAG>
   ```
4. **Submit the job:** fill in `deploy/vertex/train-job.yaml`, then
   ```bash
   gcloud ai custom-jobs create --region=<REGION> --display-name=stepwise-qwen3-4b-lora --config=deploy/vertex/train-job.yaml --service-account=stepwise-train@<PROJECT>.iam.gserviceaccount.com
   ```
   Progress: Vertex AI > Training > Custom jobs, the job's logs, and the W&B run. Outputs land in
   `gs://<BUCKET>/ms3/models/<run>/`.

Vertex AI mounts Cloud Storage at `/gcs`, so the script reads `gs://...` paths as files. The W&B key is read at
run time from Secret Manager with the job's service account (`WANDB_SECRET`); it never appears in the job spec.

**Cost:** an L4 machine (`g2-standard-8`) costs roughly $1 per hour and is billed only while the job runs; two
epochs on 5,778 essays are expected to take one to two hours.

## 5. Colab (development, or documented equivalent)

The same code runs in a Colab GPU notebook: clone the repository, `pip install` the packages in
`services/train/pyproject.toml`, upload the three split files and `manifest.json`, and run
`python services/train/train.py --config services/train/configs/qwen3-4b-lora.yaml --data-dir <folder>
--output-dir <folder>` with `quantization: 4bit` for a 16 GB T4. Runs log to the same W&B project. The submitted run
is the Vertex AI job; Colab is the fallback if GPU quota is not granted, to be agreed with the TF.

## 6. Reproducing a run

A run is identified by the training image digest, the config file (its `config_sha`), the data
`split_snapshot` and the seed, all recorded in `results.json` and W&B. Rerunning the same image and config on the
same splits reproduces the run up to GPU non-determinism.
