# Candidate replacement data: evidence before training

The user requested a better dataset if the Writing9 A/B/C pilot remains unsuccessful, and then explicitly chose to retain the IELTS four-criterion task. ELLIPSE is therefore excluded as a replacement task. These candidates are audited separately; none has been mixed into the existing validation or test sets. A new dataset requires a new benchmark and its own controls. A score improvement across different datasets is not a model improvement on a common benchmark.

| Candidate | Verified evidence | Fit and current decision |
| --- | --- | --- |
| [ELLIPSE](https://github.com/scrosseye/ELLIPSE-Corpus) | The [original paper](https://zenodo.org/records/11217937) describes two trained human raters. Author release specifies CC BY 4.0 and filters unreliable texts/raters. Pinned public training CSV actually has 3,911 unique essays, no missing text or target scores, and no duplicate normalized texts. | Excluded as a replacement task by the user's explicit preference. Native Overall + Cohesion/Syntax/Vocabulary/Phraseology/Grammar/Conventions scores are 1–5. These are not IELTS TR/CC/LR/GRA. Do not rescale or relabel them as IELTS. |
| [EWCCE-DATA v1](https://data.mendeley.com/datasets/cd874w6g5k/1) | Publisher describes 200 handwritten examination scripts independently marked by two certified English language instructors using four IELTS writing criteria; CC BY 4.0. The complete 105,136,916-byte archive was downloaded and its publisher SHA-256 verified. | Quarantined after file inspection: archive contains 200 PDFs and no structured score table. Sampled pages 1 and 50 are 100–150-word paragraph exercises, without four scores visible. This is incompatible with assuming a ready-to-train IELTS Task 2 corpus. Do not manufacture labels from the publisher's description. Detailed evidence is in [ewcce-audit.json](ewcce-audit.json). |
| [5,088-essay IELTS study](https://www.nature.com/articles/s41598-026-43318-w) | Paper describes expert-rated four-trait IELTS essays and points to [its GitHub repository](https://github.com/Owenxu0409/LLMs-AES-IELTS). Recursive tree at commit `e4bf513e333a631da6ede65709def50c7aa0fb50` contains code, logs and READMEs but no dataset file. | Not presently usable as an available, licensed training dataset. Do not infer that a paper's data-availability link supplies its claimed corpus. |

## Reproducibility and limits

ELLIPSE source commit: `710963bbf1acf23a28e40643d9f937d06f047dd4`. Training CSV SHA-256: `782344e99668a3ff508d7410c0eb6e36da70f3b28f81c96e367f1ca04924b06c`. Detailed native score distributions are in [ellipse-audit.json](ellipse-audit.json). The current file contains 44 distinct prompt labels, whereas the paper's description refers to 29 prompts; do not assume release versions have identical prompt inventories. The official test archive has not been opened.

Only essay text and an appropriate task prompt may become model inputs. Human targets are output labels. Demographics and supplied linguistic summary features are excluded. Any new experiment must preserve original wording, group duplicate/related essays before splitting, cover available score bands, and reserve an untouched test set. Sparse extreme bands cannot be manufactured or claimed covered when absent.

The existing Writing9 labels have not been verified as examiner judgments. Larger Writing9 mirrors reproduce the same upstream provenance and therefore do not solve the label-quality problem. Datasets explicitly marked as synthetic or LLM-scored are not treated as human gold labels.

Raw corpus files stay under ignored `runtime/ms3/dataset-candidates/`; only provenance and aggregate audits are versioned. No new paid training has been started for a replacement corpus.

## Prepared human-review material

A blind 64-response packet is available privately at `runtime/ms3/human-review/blind-review-64.csv`. It contains the original prompt and uncorrected essay, blank independent reviewer and consensus columns, and no website/model scores or feedback. These 64 responses exclude all 128 examples used by the A/B/C experiment, and their families do not overlap the original training pool. The accompanying private README explains independent marking and disagreement handling. Aggregate selection evidence is in [human-review-packet.json](human-review-packet.json).

This is preparation for review, not an acquired human-labelled dataset. No ratings, annotator qualifications, inter-rater reliability or model accuracy against this packet are claimed. No reviewer has been contacted and nothing has been shared externally.
