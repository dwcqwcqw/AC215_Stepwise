# MS3 data preparation: essays for the scoring model

The `essays` container prepares the training data for the MS3 scoring model: it downloads the pinned essay dataset,
checks it, cleans it, and splits it into training, validation and test sets with no prompt in two sets. The model
training, evaluation and deployment steps read its outputs; they are owned by other team members and are not part of
this container.

Related documents: [ms3-data-source.md](ms3-data-source.md) (source review and label decisions) and
[ms3-prompt-families.md](ms3-prompt-families.md) (how prompts are grouped).

## 1. Run it

Docker Desktop running, from the repository folder:

```bash
docker compose --profile ms3 run --rm essays
```

The container follows the MS2 pattern (Dockerfile + `pyproject.toml` + `uv.lock`) and sits under the `ms3` profile in
`compose.yaml`, so `make run` / `scripts\run.cmd` are unchanged. `make ms3-data` runs the same command. The first run
downloads the dataset (about 30 MB) and the embedding model (`BAAI/bge-small-en-v1.5`, cached in `runtime/model-cache`).

## 2. What it does, in order

1. **Download and verify** the dataset pinned in `data/ms3/sources.lock.json`; stop if its SHA-256 differs.
2. **Check the schema** and drop the GPT-generated advice columns.
3. **Group the questions into prompt families** (typos, rewordings, reviewed merges): 140 -> 135 -> 130 groups.
4. **Audit** the raw data (`audit.json`): nothing is removed at this step.
5. **Clean**: remove reviewed exclusions, invalid scores, half-band criterion scores and duplicate essays. Every
   removed row is written with its reason to `quarantine.jsonl`.
6. **Split** whole prompt families into train / validation / test (80 / 10 / 10, seed 215); a family with more than
   2% of all essays always goes to training. `check_split` stops the run if an essay or a family is in two splits.
7. **Question-essay alignment check**: flag essays that look closer to another prompt than to their own question
   (`alignment_review.jsonl`), for review.
8. **Token lengths** (optional): count question + essay tokens for the training model's tokenizer and list essays
   over the limit.
9. **Freeze**: compare the split with the committed essay IDs in `data/ms3/split_ids.json`; stop if it differs.
10. **Write** the splits and the manifest.

## 3. Outputs

In `runtime/data/ms3/processed/` (Git-ignored):

| File | Content |
|---|---|
| `train.jsonl`, `val.jsonl`, `test.jsonl` | one essay per line: `essay_id`, `topic`, `question`, `essay`, `group` (prompt family), `scores` (TR, CC, LR, GRA), `overall`, `overall_listed`, `word_count` |
| `manifest.json` | the data version: `source_snapshot`, `split_snapshot`, each split's row count, family count, word counts and SHA-256, the rules and settings, removal counts, the grouping steps, the alignment summary, token lengths, frozen-split status |
| `audit.json` | facts about the raw data |
| `quarantine.jsonl` | every removed row with `quarantine_reason` |
| `alignment_review.jsonl` | essays flagged by the alignment check, largest gap first |

In Git (`data/ms3/`):

| File | Content |
|---|---|
| `sources.lock.json` | URL, revision, SHA-256 of the dataset; `training_approved` |
| `prompt_merges.json` | reviewed prompt merges |
| `essay_exclusions.json` | reviewed essay exclusions (e.g. confirmed question-essay mismatches) |
| `split_ids.json` | the frozen split: essay IDs per split and `split_snapshot`, no essay text |

## 4. Results on the pinned data

| Step | Result |
|---|---|
| raw essays | 8,049 |
| removed | 821 half-band criterion scores, 6 duplicates (827 rows in `quarantine.jsonl`) |
| kept | 7,222 |
| prompt groups | 130 (about 135 distinct prompts) |
| split | train 5,778 essays (74 groups), validation 722 (36), test 722 (20) |
| `source_snapshot` | `ac703289e96cdbd7` |
| `split_snapshot` | `f2b5150b0990d24e` |
| alignment flags (margin 0.05) | 156: train 124, validation 13, test 19 |
| token lengths (`Qwen/Qwen3-0.6B`) | median 376 / 368 / 361, longest 905; none over 1,024 |

**Alignment check.** The similarity of an essay to its own question has median 0.84 and 5th percentile 0.74
(bge-small, cosine). The gap is how much closer the nearest other prompt is. How many essays are flagged depends on
the margin:

| Margin | 0 | 0.02 | 0.05 | 0.08 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|---|---|
| Flagged | 389 | 255 | 156 | 110 | 88 | 56 | 30 |

From reading samples: above a gap of about 0.15 almost every flag is a real mismatch (an essay on another prompt, a
Task 1 chart report, a letter); between 0.08 and 0.15 most are; around 0.05 most essays answer their own question
from a related angle. Of the 24 kept texts that open like a letter or a Task 1 report, 22 are flagged at 0.05; of
the other two, one is in fact on topic. The default margin is therefore 0.05: it catches nearly all off-task texts and
leaves a list short enough to review by hand.

No essay has been excluded yet: `data/ms3/essay_exclusions.json` is empty until the flags are reviewed (section 6).
Every confirmed exclusion changes the split, so the frozen IDs are then rewritten.

## 5. The frozen split

`data/ms3/split_ids.json` fixes which essays are in each split before any model is trained or compared, so every
model and baseline (fine-tuned Qwen, unadapted Qwen, Gemini with RAG) is evaluated on the same held-out essays. It
holds IDs only, so no essay text enters Git.

- Each run compares its split with the file and stops if any essay moved or the `split_snapshot` changed.
- A deliberate change (e.g. a new reviewed exclusion) is made with `MS3_UPDATE_FROZEN=1`; review the difference and
  commit the new file. Models trained on the old split must then be re-evaluated.
- Evaluation code reads the test IDs from this file, not from a re-run of the split.

## 6. Reviewing alignment flags

1. Run the container and open `runtime/data/ms3/processed/alignment_review.jsonl`. Each line shows the essay's
   question, the start of the essay, its similarity to its own question, and the closest other prompt.
2. For each essay that really answers a different question, add it to `data/ms3/essay_exclusions.json`:
   `{"essay_id": "...", "reason": "answers <other prompt>", "reviewed": "YYYY-MM-DD"}`.
3. Rerun with `MS3_UPDATE_FROZEN=1`, then commit `essay_exclusions.json` and `split_ids.json` together.

## 7. Settings

Environment variables, set in `.env` or on the command line; defaults in `compose.yaml`. Every value used is
recorded in the manifest.

| Variable | Default | Meaning |
|---|---|---|
| `MS3_SPLIT_SEED` | 215 | seed for the split order |
| `MS3_DROP_HALF_BANDS` | 1 | `0` keeps essays with half-band criterion scores |
| `MS3_QUESTION_SIMILARITY` | 0.5 | typo grouping threshold; `0` groups identical texts only |
| `MS3_MEANING_SIMILARITY` | 0.91 | rewording threshold; `0` skips the step |
| `MS3_ALIGNMENT_CHECK` | 1 | `0` skips the alignment check |
| `MS3_ALIGNMENT_MARGIN` | 0.05 | flag an essay when another prompt is at least this much closer (cosine) than its own question; `0` flags every essay closer to another prompt |
| `MS3_TOKENIZER` | (empty) | Hugging Face tokenizer of the training model, e.g. `Qwen/Qwen3-0.6B`; empty skips the token count |
| `MS3_MAX_TOKENS` | 1024 | input limit used for the over-limit list |
| `MS3_UPDATE_FROZEN` | 0 | `1` rewrites `data/ms3/split_ids.json` |

Changing a setting that alters the split makes the frozen check fail, by design.

## 8. As a pipeline step on Google Cloud

The container reads and writes only through `DATA_DIR` (default `/data`), `ARTIFACTS_DIR` (`/artifacts`) and
`MODEL_CACHE` (`/cache`). Vertex AI mounts Cloud Storage at `/gcs/<bucket>`, so the same image runs as the
"validate and prepare data" step of a Vertex AI pipeline or custom job with, for example:

```
DATA_DIR=/gcs/<bucket>/data  ARTIFACTS_DIR=/gcs/<bucket>/artifacts  MODEL_CACHE=/tmp/cache  HF_HOME=/tmp/cache/huggingface
```

The splits then land in `gs://<bucket>/data/ms3/processed/`, where the training step reads them. The reviewed lists
and the frozen IDs are baked into the image from `data/ms3/`, so the step checks the split against the committed IDs.
