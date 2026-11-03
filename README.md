# Stepwise - IELTS writing feedback and targeted model essays

AC215 Milestone 2 | Team Stepwise: Bei Li, Ernest Ferdian, Dimitris Pipinis, Xiahui Huang.

Type or paste an IELTS Academic Task 2 question and essay, receive four criterion scores with concrete revisions, then generate a model essay for a selected writing target. Position and ideas are optional. Generated essays receive qualitative commentary, **not another numerical assessment**.

## Submission and project links

- **Course repository:** [AC215_Stepwise](https://github.com/dwcqwcqw/AC215_Stepwise) (private).
- **Submission branch:** [`milestone2`](https://github.com/dwcqwcqw/AC215_Stepwise/tree/milestone2). Use its full final commit SHA for Canvas.
- **Live application:** [stepwise-one.vercel.app](https://stepwise-one.vercel.app/) (no Vercel login required).
- **Report:** [PDF](docs/Stepwise_MS2_Report.pdf) | [Markdown](docs/report.md).
- **Presentation outline:** [docs/presentation.md](docs/presentation.md).
- **Official requirements:** [AC215 Milestone 2](https://harvard-iacs.github.io/2026-AC215/milestone2/).

## Run the complete pipeline

Prerequisites: Docker with Compose v2, Python 3, make on Linux/macOS, an authorized gcloud login, and a Google Cloud project with billing and Vertex AI access. Follow [setup instructions](docs/setup.md) before the launch command:

```bash
git clone --branch milestone2 https://github.com/dwcqwcqw/AC215_Stepwise.git
cd AC215_Stepwise
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
export GOOGLE_CLOUD_LOCATION=global
export GEMINI_MODEL=gemini-3.5-flash
export STEPWISE_AUTH_DIR=/dev/shm/stepwise-auth
python3 scripts/cloud-auth.py > /tmp/stepwise-auth.log 2>&1 &
make run
```

On hosts without `/dev/shm`, use a private temporary directory for `STEPWISE_AUTH_DIR`. The helper refreshes short-lived tokens; credentials are not committed. The configured model must be available to your project. Full verification makes real billable model calls.

Open http://localhost:8080. API docs are at http://localhost:8000/docs. `make run` builds the containers, starts the dependency chain, verifies feedback/retrieval/generation, and saves artifacts. `make test` runs Python tests without provider calls; `npm ci` then `npm test` runs browser/gateway tests. `make verify` repeats real integration checks; `make stop` retains generated data.

### Running the pipeline in Windows

Prerequisites: running Docker Desktop, Git, Python 3, the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), and a project with billing and Vertex AI enabled. Run commands in PowerShell from the repository root. Create `.env`:

```dotenv
GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
GOOGLE_CLOUD_LOCATION=global
GEMINI_MODEL=gemini-3.5-flash
STEPWISE_AUTH_DIR=./runtime/auth
```

Sign in once and select the project:

```powershell
gcloud.cmd auth login
gcloud.cmd config set project YOUR_PROJECT_ID
```

If multiple Google accounts cause a sign-in problem, open the printed authentication link in a browser profile signed in to the authorized account. Keep PowerShell open during sign-in. Launch the full pipeline with Dimitris' Windows script:

```powershell
scripts\run.cmd
```

The script writes a short-lived token before verification. Rerun it to refresh authorization for a later session. Windows execution is documented by the contributor; the submission-time automated test run uses macOS/Linux-compatible Python and JavaScript tooling.

## Architecture and RAG

```mermaid
flowchart LR
    PDF[Two official IELTS PDFs] --> I[ingest: hashes and table parsing]
    I --> C[chunk: parent cells and child statements]
    C --> E[index: CPU BGE embeddings]
    E --> Q[(Qdrant)]
    UI[Typed essay interface] --> G[Same-origin gateway]
    G --> API[Python FastAPI]
    Q --> API
    API --> V[Gemini through Vertex AI]
    V --> CHECK[Evidence and output validation]
    CHECK --> UI
```

The `compose.yaml` pipeline has five custom Python services (`ingest`, `chunk`, `index`, `api`, `web`) and upstream Qdrant. Each custom service has a Dockerfile, `pyproject.toml` and frozen `uv.lock`. The teacher's template uses `src/` and ChromaDB; our equivalent component boundaries live under `services/` and use Qdrant.

Only the [IELTS Writing Band Descriptors](https://ielts.org/cdn/ielts-guides/ielts-writing-band-descriptors.pdf) and [IELTS Writing Key Assessment Criteria](https://ielts.org/cdn/ielts-guides/ielts-writing-key-assessment-criteria.pdf) enter the active corpus. PyMuPDF preserves task/criterion/band table relationships. Parent cells retain complete standards; child records retain individual paragraphs, source hashes, PDF pages and parent IDs.

The active index contains **359 records**, including 80 descriptor cells, 238 paragraph statements (119 for Task 2), and supporting definitions/rules/checks. FastEmbed runs `BAAI/bge-small-en-v1.5` with CPU ONNX: 384 dimensions and cosine similarity. Index ID: `34ed51cdcb06ed7c`. Draft scoring loads the complete Task 2 band ladders; the separate semantic retrieval example filters by task, criterion and adjacent integer bands.

Compose stores PDFs/chunks under `runtime/data`, vectors under `runtime/qdrant`, and receipts under `runtime/artifacts`. Production packages a frozen snapshot and loads it into process-local Qdrant memory. Vercel serves the public UI and authenticates to private Cloud Run using OIDC; the runtime service account calls Vertex AI. No Cloud Shell session is required for the deployed application.

## Model workflow

- **Review:** four parallel criterion calls check all 119 Task 2 statements. The backend validates citations, evidence and limiting features, derives integer criterion bands, and calculates the equal-weight mean with half-up rounding to the nearest 0.5.
- **Generate:** one writing call uses the target, original essay and optional overrides; one commentary call adds four-criterion advice and revision examples. For half-band goals, observations reference the lower published integer band and refinements may use either adjacent band. The displayed target is a writing goal, not a newly measured score.
- **Reliability:** real processing events, bounded retries, provider fallback and explicit errors; unchecked partial model results are not rendered as valid assessments.

## Milestone 2 deliverable map

| Requirement | Implementation and evidence |
| --- | --- |
| Container environment and setup | [Setup](docs/setup.md), [cloud screenshot](docs/evidence/cloud-running.png), [deployment](deploy/README.md) |
| One-command end-to-end pipeline | [Compose](compose.yaml), [launcher](scripts/run.sh), Dockerfile/uv files under [services](services), [pipeline log](docs/evidence/pipeline.log) |
| Data/version tracking | [Source lock](data/sources.lock.json), [chunking](services/chunk/main.py), [indexing](services/index/main.py), [corpus receipt](docs/evidence/two-source-cleanup.json) |
| RAG query-to-context example | [Retriever](shared/retrieval.py), [sample request/result](docs/evidence/retrieval_example.json), [40-band coverage receipt](docs/evidence/two-source-http.json) |
| Mock-up and working UI/backend | [Wireframe](docs/wireframe.md), [screenshots](docs/wireframe%20image), [interaction design](docs/application.md), live app above |
| Recorded model-backed execution | [Release receipt](docs/evidence/target-commentary-release.json), [provider output](docs/evidence/target-commentary-provider.json) |
| Merged submission validation | [Submission checks](docs/evidence/submission-validation.json) |

Recorded release evidence includes a target-6.5 model essay of 289 words in approximately 26 seconds, with all four commentary panels inspected. These are individual functional observations, not score-accuracy or p95 latency claims. Text input is the current modality; vision training and open-model fine-tuning are outside this milestone implementation.

## Milestone 3 (in progress): data preparation

This branch holds the MS3 **data preparation** step: the essay data that the scoring model is trained and evaluated
on. Model training, evaluation, deployment and the pipeline are built by other team members on their branches.
Guide: [docs/ms3-data.md](docs/ms3-data.md); source review: [docs/ms3-data-source.md](docs/ms3-data-source.md);
prompt grouping: [docs/ms3-prompt-families.md](docs/ms3-prompt-families.md).

**Changes since MS2** (the MS2 pipeline and `make run` / `scripts\run.cmd` are unchanged):

- `services/essays`: new container. Downloads the pinned essay dataset (`data/ms3/sources.lock.json`, SHA-256
  checked), audits it, removes half-band criterion labels and duplicates (every removed row kept with its reason in
  `quarantine.jsonl`), and splits it into train / validation / test by **prompt family** (typed variants and
  rewordings of one prompt grouped together), so test essays answer prompts never seen in training. Flags essays that
  look closer to another prompt than to their own question for review, optionally counts tokens for the training
  model, and writes the splits and a manifest with `source_snapshot` and `split_snapshot` IDs.
- `data/ms3/`: reviewed prompt merges (`prompt_merges.json`), reviewed essay exclusions (`essay_exclusions.json`) and
  the **frozen split** as essay IDs only (`split_ids.json`); the container stops if its split differs from it.
- `shared/ms3_data.py`: the data rules, with unit tests in `tests/unit/test_ms3_data.py`.
- `compose.yaml`: the `essays` service under the `ms3` profile; `Makefile`: `ms3-data`.

**Run it locally** (Docker Desktop running; from the repository folder):

```bash
docker compose --profile ms3 run --rm essays
```

Outputs go to `runtime/data/ms3/processed/` (Git-ignored). On Google Cloud the same image runs as the data step of a
Vertex AI pipeline by pointing `DATA_DIR` at a Cloud Storage path (docs/ms3-data.md, section 8).

## Code navigation

- `services/ingest/main.py`: verified download and PyMuPDF table/paragraph extraction.
- `services/chunk/main.py`: structural parent/child chunks and snapshot manifest.
- `services/index/main.py`: vectorization, Qdrant upsert, count checks and retrieval example.
- `shared/retrieval.py`: embedding model, database loading, semantic and complete-rubric retrieval.
- `shared/assessment.py`, `shared/band_matching.py`: scoring, evidence validation, arithmetic and writing.
- `shared/model_commentary.py`: qualitative target-grounded coaching without rescoring.
- `services/api/main.py`: request contracts and endpoints.
- `services/web/static/`: HTML/CSS/JavaScript UI and streamed progress.
- `api/gateway.mjs`, `deploy/cloudrun/`: Vercel-to-Cloud-Run authentication and production packaging.
- MS3: `services/essays/main.py` (essay data, prompt families, alignment check, split, frozen IDs),
  `shared/ms3_data.py` (data rules).

See [data documentation](docs/data.md), [engineering decisions](docs/decisions.md), [current commentary design](docs/model-essay-commentary.md) and [evidence index](docs/evidence/README.md). Earlier experimental designs remain in their release-specific documents; the request handlers define the active behavior.
