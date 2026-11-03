# MS3 essay data: source review

What the training data is, where it comes from, what we know and do not know about it, and the decisions taken.
How to run the data step: [ms3-data.md](ms3-data.md). Prompt grouping: [ms3-prompt-families.md](ms3-prompt-families.md).

## Source

| Item | Value |
|---|---|
| Dataset | Hugging Face `chillies/ielts-writing-task2-essays` |
| Pinned revision | `fa42fa7a2b02941e002cfbf5146c3176ba21f413` |
| File SHA-256 | `634370b1a7c306bf6154f7294fe0d74f4cc9099243175023da806e2e11614128` (checked on every run) |
| Lock file | `data/ms3/sources.lock.json` |
| Size | 8,049 essays, IELTS Writing Task 2 |
| Card claims | "128 real IELTS exam questions categorized into 25 topics"; licence CC BY 4.0 |
| Origin | essays and scores from the Writing9 website (per our MS1 statement of work) |
| Columns used | `essay_id`, `topic`, `question`, `essay_text`, the four criterion bands, `overall_band` |
| Columns not used | `gpt_advices`, `gpt_positive_highlights` (GPT-generated feedback; dropped on reading) |

## What we do not know

- **Who scored the essays.** The scores are third-party labels from a website, not verified IELTS examiner scores.
  Writing9 also offers an automated essay checker; the card does not say whether these scores come from it or from
  human raters. Agreement with these labels is therefore not examiner accuracy. Three findings point away from
  examiner scores: 821 essays have half-band criterion scores (official criterion scores are whole bands); 847 listed
  overall bands disagree with the four criteria; and essays that answer a different question usually get a lower Task
  Response (mean 5.0-5.5 against 6.2 overall) but not reliably: 25 of 110 clear mismatches (alignment gap >= 0.08)
  have Task Response 7 or higher, one of them 9. The recorded question and `topic` agree with each other in these
  cases, the site's own feedback was written against the recorded question, and no neighbouring row carries the
  question the essay answers, so the mismatch is in the submission, not a row shift in the file.
- **Reuse rights.** The card declares CC BY 4.0, but the essays were written by website users, and the card does not
  document their consent or the website's terms. Until the team confirms reuse, `training_approved` is `false` in the
  lock and every manifest records that results are provisional.
- **The 128 prompts.** The card gives no list and no prompt ID, so the figure cannot be checked; our grouping finds
  about 135 distinct prompts ([ms3-prompt-families.md](ms3-prompt-families.md)).

## Label decisions

| Decision | Why | Effect |
|---|---|---|
| `task_achievement_band` is read as Task Response (TR) | the column uses the Task 1 name, but every essay answers a Task 2 question | recorded in the audit |
| Essays with a half-band criterion score are excluded | official criterion scores are whole bands | 821 essays (TR 816, CC 16); `MS3_DROP_HALF_BANDS=0` keeps them |
| The overall band is recalculated as the half-up mean of the four criteria | the listed overall disagrees with the criteria in 847 essays | the listed value is kept as `overall_listed` |
| Duplicate essays (same text after normalising case and punctuation) are removed | a copy in two splits would leak | 6 removed (7 before the half-band rule) |
| Essays that do not answer their recorded question are excluded | the label describes a mismatched pair and is useless for a question-aware scorer, whatever the score | 135 of the 156 flagged essays, reviewed 2026-11-02 (26 read, 109 by a similarity threshold); 21 read and kept; see [ms3-data.md](ms3-data.md) section 6 and `data/ms3/essay_exclusions.json` |

Bands 0-3 are almost absent, so a model trained on this data cannot learn the lowest bands.

## Where the data is kept

- The raw corpus and the processed splits stay in `runtime/data/ms3/` (Git-ignored), never in Git or an image.
- Git holds only the lock (URL, revision, SHA-256), the reviewed lists (`prompt_merges.json`,
  `essay_exclusions.json`) and the frozen split as essay IDs (`split_ids.json`), with no essay text.
- Removed essays are kept with their reason in `runtime/data/ms3/processed/quarantine.jsonl` (the audit trail).
