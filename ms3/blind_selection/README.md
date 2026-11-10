# Blind-set selection: archived source code

The files in this directory are **byte-for-byte copies of the original scripts** used to select the 72-essay Writing9 cohort, preserved here for code review and provenance:

- [`lock_cohort_original.py`](lock_cohort_original.py) — filters and balances candidates, excludes previously used or similar essays, and writes the input, reference, and cohort locks.
- [`lock_holdout_helpers_original.py`](lock_holdout_helpers_original.py) — provides the original similarity and grammar-band helpers invoked by the selector. It also contains an earlier, separate holdout-selection `main()`; that earlier cohort is not the 72-essay benchmark.
- [`../writing9_diverse.py`](../writing9_diverse.py) and [`../data.py`](../data.py) — the task filtering, label validation, category and normalization helpers imported by the helper script.

These are historical scripts, not a standalone reproducibility package. The original selector resolves files relative to its own location and uses the helper through `run_path`; **do not execute these archived copies directly**. It also requires the pinned Writing9 source snapshot and every historical input listed in [`blind-lock.json`](../../data/ms3/matched/blind-lock.json), which are not included in Git. The list includes prior train, validation, test, and comparison files; their hashes and the seed are recorded in the lock. Without those exact inputs, reproducing the original candidate exclusions and the final 72 IDs is not established. Do not replace missing historical inputs with empty files or assume a new sample is equivalent.

## Selection and locked artifacts

The source is the pinned Writing9 `data/test.jsonl` snapshot identified by [`source-lock.json`](../../data/ms3/matched/source-lock.json). Eligible examples have four valid scores, pass the Task 2 filter and contain 150–380 words. The original code excludes prior IDs, exact normalized matches, and near duplicates with question-token or essay 5-gram Jaccard similarity at least 0.80. It uses the deterministic seed `stepwise-expanded-test-72-215` and selects 24 examples per grammar-score stratum: low `< 6`, middle `6–<7.5`, high `≥ 7.5`. A greedy ordering balances question types, topics, and topics within each grammar stratum, with a seeded hash as the tie-breaker. The resulting cohort has 72 distinct normalized-question families. Site scores are reference labels, not independently verified IELTS examiner scores.

The resulting ordered IDs and question-family hashes are committed in [`blind-registry.json`](../../data/ms3/matched/blind-registry.json). The source revision, historical input hashes, counts and output hashes are in [`blind-lock.json`](../../data/ms3/matched/blind-lock.json). The reported comparison uses the 70 essays for which both Gemini arms and both trained scorers had results. The 72-essay cohort was later reused in development comparisons, so it is not a fresh holdout for the entire project.

## Reconstruct the locked articles

To retrieve the already selected articles and verify their input and reference hashes, use [`ms3/matched_data.py`](../matched_data.py). It reconstructs **the locked 72 records** from the pinned source and verifies the registry and hashes; it does not rerun the historical selection procedure. With the project dependencies installed, from the repository root:

```sh
python - <<'PY'
from ms3.matched_data import blind_data
rows = blind_data(include_references=True)
print('Verified locked essays:', len(rows))
print('First ID:', rows[0]['id'])
PY
```

The call downloads the pinned source if needed; it does not print or export essay text unless the caller explicitly does so. The original selection scripts require access to the separate historical runtime files described above.
