# Candidate data review — 2026-10-31

## Evidence

The downloaded parquet matches the MS2 immutable revision and SHA-256. It has 8,049 rows.
The [publisher's card](https://huggingface.co/datasets/chillies/ielts-writing-task2-essays)
declares CC BY 4.0, identifies Writing9 as upstream, and lists fine-tuning among intended uses.
Credit: Hugging Face user `chillies`; upstream essay collection: Writing9 and its contributors.
This review does not independently establish the uploader's authority over every upstream essay.
Do not redistribute the essay corpus in the repository or describe upstream rights as verified.

The same publisher's [discussion of a related, older dataset](https://huggingface.co/datasets/chillies/IELTS-writing-task-2-evaluation/discussions/7)
describes approximate human-sourced labels and model-generated feedback. That statement is
not verification of the exact current dataset's individual labels. None are treated as official
examiner ground truth. Generated advice/highlights are excluded from this experiment.

## Automated findings

- 8,049 original records; 7 normalized exact essay duplicates removed; 8,042 retained.
- 1,970 raw question strings. Near-identical prompt/essay grouping produces 238 groups;
  train 5,605, validation 1,241, test 1,196, with no group crossing a split.
- 512 original records have a criterion-score mean more than 1 band from their overall score.
  This is an inconsistency flag, not proof of which score is wrong. Overall scores are not used
  as training targets in the four-criterion pilot; they are not silently replaced.
- All four criterion targets pass finite/range/half-band schema checks. Those checks do not
  establish correctness of the scores or alignment of each essay with its paired question.

## Small manual alignment check

Reviewed four training records selected by the same deterministic ID ordering used by the
pilot (not a random population sample). Record `63deec2296e92a00181aca28` pairs a question
about history versus science education with an essay about traffic congestion. Its third-party
Task Response target is 6. The other three reviewed pairs are topically aligned at a broad
level, although this does not validate their scores or complete task coverage. One mismatch
in this small convenience sample is evidence of a concrete issue, not a population error-rate
estimate. The initial engineering pilot does not establish scoring quality or data correctness.

## Experiment boundary

The user's request authorizes a course research experiment using the report's sources.
The publisher's CC BY declaration is the stated basis for the proposed limited experiment;
upstream reuse rights and score provenance remain material uncertainties. This is not a claim
of independently cleared rights or an approval for commercial use or corpus redistribution.
Keep raw data and example-level outputs in private runtime/project storage. Report agreement
with these third-party labels, including failures and dataset caveats, rather than examiner accuracy.

The pilot and full run must remain separate W&B runs. Reserve a held-out test set, avoid choosing
hyperparameters from test results, and do not automatically replace deployed Gemini grading with
this model. A separate current-baseline comparison is still required.
