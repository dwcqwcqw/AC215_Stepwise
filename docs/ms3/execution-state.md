# MS3 execution state — in progress, 2026-10-31

This is a progress record, not a claim that MS3 is complete.

- Repository: https://github.com/dwcqwcqw/AC215_Stepwise. Base `bei-li` commit `77f44704bbe8ba5ef0df4626d4168fc8364f3465` verified against origin.
- Working checkout: `/Users/baileyli/Documents/ChatGPT/APCOMP 215/stepwise-sample-update`, branch `milestone3`. Original dirty `stepwise` checkout left untouched. No remote MS3 publication yet.
- User authorized total incremental cloud budget **USD 50** and Qwen's latest small model. Official small releases verified: Qwen3.5-0.8B/2B/4B; selected **Qwen/Qwen3.5-0.8B**, revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Prepared data in ignored `runtime/ms3/data`: 5,605 training, 1,241 validation, 1,196 test records; audit hashes in `data-audit.json`. Rights/label limitations in `data-review.md`.
- Tests: 183 Python unit tests pass under Python 3.12.2; six JavaScript tests pass under Node 24.15.0 after `npm ci --ignore-scripts`. Production Node target is 22.x; that runtime has not been exercised here.
- Vertex pipeline compiles locally with KFP 2.10.1 and google-cloud-pipeline-components 2.19.0. Compilation is not evidence of execution. Linux training dependency lock resolves successfully; actual model loading/training remains untested.
- Existing public application `/api/ready` verified ready, 359 points, Gemini 3.8 Flash with 3.5 Flash fallback. Baseline runner is evaluating eight held-out records; example outputs stay in ignored `runtime/ms3/gemini-baseline`.

## Cloud setup and authorized scope

- Original project: `stepwise-ac215-20261010`, project number `238092527041`, account `bel472@g.harvard.edu`.
- Cloud console tab `2122834338`, Chrome Harvard browser `4`. Embedded Cloud Shell iframe name `I0_1793446648125`. Original terminal tab 0 is CLI-authorized. A second terminal tab was opened but has no CLI authorization; avoid using it for API calls.
- Compute API and Secret Manager API enabled. User separately approved only (a) output creation in the MS3 bucket and (b) reading the MS3 W&B secret for existing `stepwise-runtime` identity. Applied bucket `roles/storage.objectCreator` and secret `roles/secretmanager.secretAccessor`; no broad project role was added.
- Bucket: `gs://stepwise-ms3-output-238092527041`, `us-central1`, uniform access.
- W&B account/team `bel472-kkr`. The user approved a dedicated key named `stepwise-ms3-20261031`. It was entered without terminal echo into **Secret Manager version 1** at `projects/238092527041/secrets/stepwise-ms3-wandb/versions/1`. Credential value is not in source or this record. Temporary key and OAuth code variables were cleared from browser runtime.
- Organization policy rejects automatic/global secret replication. Secret was created with user-managed replication in `us-central1`; organization policy was not changed.
- Full Service Usage quota pagination inspected: 380 metrics. Regular T4/L4 buckets do not expose a positive effective limit; Spot T4 has effective limit 1 in `us-east1` and `us-west1`. Use `SPOT` in `us-east1` for the pilot; availability is still unproven.

## Build in progress

- Final training source archive SHA-256: `41f394961a8cab372b9e02939584c1683184c826b2583a019915826efef636d6`.
- Cloud upload auto-renamed the second archive to `/home/bel472/stepwise-ms3-source-20261031.tar_(1).gz`. Exact checksum was verified before extracting to `/home/bel472/stepwise-ms3-20261031`.
- Source corresponds to local commit `3ccea0a` for the training container; later baseline/docs changes are outside that image.
- Build ID **234ab2ee-40f5-4b60-8db9-6244281a6d7f**, region `us-central1`. Uses existing `stepwise-build` identity, existing `stepwise` Artifact Registry and existing Cloud Build staging bucket.
- Image tag: `us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training:3ccea0a`. Must resolve successful image digest before creating a training job.
- No GPU training job has been submitted. No MS3 API deployment, training results or W&B training curves yet. Paid build/baseline work is underway; actual billed total has not been retrieved.

## Next work

1. Inspect build result/logs; resolve any actual model/dependency errors with the small `ms3/pilot.json` run before scaling.
2. Submit bounded Spot T4 CustomJob in `us-east1`, existing `stepwise-runtime` identity, dedicated secret resource above, unique bucket prefix. Pilot config must be passed explicitly.
3. Measure pilot duration and evaluate honest baseline/adapted label agreement. Keep cumulative costs within USD 50 before a full run.
4. Execute automated Vertex workflow, not merely compile it. The nested CustomJob component may require existing service-account `actAs` permission; do not silently add privileges beyond the two resources the user approved.
5. Complete matching Gemini/RAG baseline evaluation, tested trained-model API integration, monitoring deployment, and runtime evidence.
6. Update README/report/slides with actual results, push `milestone3`, provide full commit hash for the user's Canvas submission. Do not submit to Canvas or contact TF without instructions.

Browser file upload via extension failed because file-URL access is disabled. Native macOS file picker worked without changing extension permissions. To select an absolute path use `chromeApp.pressKey('command+shift+g')` (lowercase modifier names), then paste path, Return, Return. Ensure the cloud tab is foreground first. Native browser interactions must use cua_repl; shell commands may use normal terminal tools. Local shell network requests need the existing system HTTP proxy `http://127.0.0.1:1082`; no proxy setting was changed.
