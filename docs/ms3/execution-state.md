# MS3 execution state — in progress, 2026-10-31

This progress record does not claim completed training, pipeline execution or deployment.

- Repository: https://github.com/dwcqwcqw/AC215_Stepwise, published branch `milestone3`.
- Base: `77f44704bbe8ba5ef0df4626d4168fc8364f3465` (`bei-li`).
- Budget: user-authorized incremental total at most USD 50.
- Model: Qwen/Qwen3.5-0.8B, immutable revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Formal data: 5,604 training, 1,241 validation, 1,196 test records. One manually confirmed
  prompt/essay mismatch is quarantined after original group assignment; test hash is unchanged.
- W&B and Secret Manager runtime integration are verified by the failed first engineering run.
- First immutable training image: `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:77427b61f0febd13e17b45573ef77dbb956c7b91e7d20bef6df193737d159013`.
- First Spot T4 job: `projects/238092527041/locations/us-east1/customJobs/5866161921668939776`.
  It loaded model weights but failed during initial prediction because the tokenizer returned
  a BatchEncoding dictionary and the code tried to read tensor `.shape` directly. Default
  platform retries also exposed an artifact overwrite error. This is not a successful run.
- Fix commit: `2256da5`: explicit dictionary tokenization and model keyword inputs, unique
  artifact attempt prefixes, create-only writes, and disabled automatic retries in the launcher.
- Patch image build: `2e5e9106-5ace-4bb6-b24b-7990e169ebad`, us-central1. Includes actual pinned
  tokenizer smoke check. The supervisor starts at most one 1,200-second Spot T4 pilot after SUCCESS.
- The matching 96-record Gemini/RAG comparison is running. Eight-record pilot metrics are in
  `gemini-pilot-metrics.json`; raw examples remain private in ignored runtime storage.
- The Vertex pipeline compiles locally; execution is still outstanding.
- Trained research API route and structured request logging are implemented and locally tested;
  deployment remains outstanding. The established Gemini/RAG flow remains the baseline.

## Resource scope

Project `stepwise-ac215-20261010`, project number `238092527041`. Existing runtime identity:
`stepwise-runtime@stepwise-ac215-20261010.iam.gserviceaccount.com`.
The user explicitly approved only resource-scoped `roles/storage.objectCreator` on
`gs://stepwise-ms3-output-238092527041` and `roles/secretmanager.secretAccessor` on
`projects/238092527041/secrets/stepwise-ms3-wandb`. No credential values are stored in source.
No broader IAM grant is authorized by this record.

Actual billed total has not been retrieved. Cost estimates must distinguish reported token
usage and bounded resource reservations from final billing. No Canvas submission or TF message
is authorized. Final evidence and slides must use actual successful executions and results.
