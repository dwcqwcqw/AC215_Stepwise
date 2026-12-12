# Stepwise · IELTS Writing Task 2

Stepwise helps learners decide what to revise in an essay. It scores four IELTS criteria, explains the scores with evidence from the draft and the official rubric, then generates a reference essay around the learner’s ideas. A separate scorer reads the reference essay without seeing the target band. The final screen compares both essays and lets the learner download the example and feedback.

[Try Stepwise](https://stepwise-one.vercel.app/) · [App QR code](docs/ms5/stepwise.png) · [Main branch deployments](https://github.com/dwcqwcqw/AC215_Stepwise/actions/workflows/ms5.yml?query=branch%3Amain) · [Release evidence](docs/ms5/release.md)

## Milestone 5

For [AC215 Milestone 5](https://harvard-iacs.github.io/2026-AC215/milestone5/), we moved the local application onto Google Kubernetes Engine (GKE), automated testing and model calibration, and connected the public website to the cluster. The final repository deliverable is the `main` branch. Earlier milestones below document the local stack and experiments.

| What we delivered | How we verified it |
| --- | --- |
| [Kubernetes deployment](deploy/k8s) with an internal load balancer and health checks | [Manual scaling log](docs/ms5/scale.log) shows **1 → 2 → 1** ready replicas and zero restarts at peak. |
| [GitHub Actions](.github/workflows/ms5.yml) for every PR and push, with deployment on successful pushes to `main` | The [release test run](https://github.com/dwcqwcqw/AC215_Stepwise/actions/runs/48920572399) passed both test jobs and measured **80.81%** backend line coverage against a 70% minimum. |
| [Automatic training and evaluation](scripts/ms5_train.py) of a calibration layer on the frozen ModernBERT MoE | [128 held-out essays](docs/ms5/calibration.json) gave a macro mean absolute error (MAE) of **1.087 bands**, down from **1.169** on the same essays. |
| Side-by-side scores, target-blind rescoring and download | The [public API check](docs/ms5/public.json) reproduced all four reference scores. A separate [browser walkthrough](docs/ms5/browser.log) verified the score differences, mobile layout and download. |

### 1. Try the public app

1. Choose **Try a sample draft** or enter a Task 2 question and your own essay. Select **Review my writing**.
2. Open a criterion to see quoted sentences, relevant rubric descriptors and a suggested edit.
3. Select **Create a model essay**, choose a target range and generate the example. Compare the scores and download the essay with its feedback.

In the [recorded public API run](docs/ms5/public.json), the same question produced these estimates.

| Criterion | Original draft | Reference essay | Difference |
| --- | ---: | ---: | ---: |
| Task Response | 5.0 | 6.5 | +1.5 |
| Coherence and Cohesion | 5.5 | 7.0 | +1.5 |
| Lexical Resource | 7.5 | 7.5 | 0.0 |
| Grammatical Range and Accuracy | 7.5 | 7.0 | −0.5 |

The clearest revision opportunities were answering the question fully and connecting ideas. The lower grammar estimate also shows why a learner should review each change. This comparison describes two texts. It cannot establish how much the learner improved. Gemini generates a new example each time, so the [browser screenshot](docs/ms5/comparison.png) shows a different reference essay.

### 2. Run locally

Install Docker with Compose v2 or later, allocate at least 6 GB of memory, and allow outbound HTTPS for the first download. On macOS or Linux, install Git, Bash, make and Python 3. Windows users can start with `.\scripts\run.cmd` from the repository root.

```bash
git clone --branch main https://github.com/dwcqwcqw/AC215_Stepwise.git
cd AC215_Stepwise
make run
curl -fsS http://localhost:8080/api/ready
make verify-score
```

Open [localhost:8080](http://localhost:8080). The score check uses the real frozen checkpoint and requires no Google credentials. For written feedback and reference essays, use a project with Vertex AI access. Run `gcloud auth login`, set `GOOGLE_CLOUD_PROJECT` to the project ID, then run `make run` and `make verify`. These calls can incur charges. Stop the local stack with `make stop`.

### 3. Deploy and scale on GKE

```mermaid
flowchart LR
    Browser --> V[Vercel UI and API gateway]
    V -->|Google OIDC| R[Private Cloud Run proxy]
    R -->|VPC| L[Internal load balancer]
    L --> G[GKE Autopilot · Stepwise pods]
    G --> M[CPU ModernBERT MoE and calibration]
    G --> Q[Bundled Qdrant · 359 rubric entries]
    G -->|Workload Identity| A[Vertex AI · Gemini]
```

We packaged FastAPI, the browser client, the verified scorer and the rubric index in one image. Each pod can complete an entire streaming request independently. We also updated the two official IELTS PDF URLs and checksums after confirming that all 121 extracted records matched the prior sources. Chunking and embedding produced 359 searchable entries.

The [deployment runbook](docs/ms5/operations.md) covers the private base image, Cloud Build, Artifact Registry, service accounts, network, Vercel configuration and rollback. For the existing cluster, an authorized operator with gcloud, kubectl and the GKE auth plugin can reproduce the manual scale exercise below. These commands change live capacity.

```bash
gcloud container clusters get-credentials stepwise-ms5 --region us-central1 --project stepwise-ac215-20261010
kubectl -n stepwise get deployment stepwise
kubectl -n stepwise scale deployment/stepwise --replicas=2
kubectl -n stepwise rollout status deployment/stepwise --timeout=15m
kubectl -n stepwise get pods -l app=stepwise
kubectl -n stepwise scale deployment/stepwise --replicas=1
kubectl -n stepwise rollout status deployment/stepwise --timeout=15m
kubectl -n stepwise get deployment stepwise
```

The [scale script](deploy/k8s/scale.sh) also waits for each ready count and records timestamps. The [captured output](docs/ms5/scale.log) demonstrates replica changes. We did not measure throughput or automatic scaling.

### 4. Test and release changes

Install Python 3.12, uv and Node.js 22 for the developer checks. Run these commands from the repository root with the Compose stack running.

```bash
npm ci && npm run build
make lint coverage
python3 scripts/coverage_gaps.py
npm test
npx playwright install chromium
make test-system
bash scripts/container-tests.sh
make verify-score
make test-system-local
python3 -m scripts.ms5_train
```

| Check | Scope and release results |
| --- | --- |
| Python unit and API integration | 324 passed and 3 optional experiment tests skipped. Tests cover readiness, scoring, feedback and generation streams, invalid input, provider failures and retries. |
| Containers | Each of ingest, chunk, index, API and web runs a [unit test inside its image](tests/containers/check.py). The pipeline exercises Qdrant through indexing and retrieval. The NGINX image validates its configuration. |
| JavaScript and browser | 6 Node tests, 2 deterministic browser flows and 1 real Compose MoE browser test passed. The separate [live verification](scripts/ms5_live.py) calls Vertex AI and checks a fresh blind rescore. |
| Line coverage | 1,310 of 1,621 lines under `services` and `shared` executed in the host Python suite. The workflow fails below 70% and uploads XML, JSON and a function-level gap report. |

The [full coverage report](docs/ms5/coverage.md) lists functions with missed lines. In particular, the host suite does not execute the ingestion or indexing entry points. Docker exercises them separately. Some model loading, retrieval and Vertex authentication paths also fall outside the host suite. Browser, worker-process and Docker execution do not inflate that percentage.

**Every PR and push** runs the tests and calibration gate. **After a merge to main**, the release job waits for both test jobs, downloads the verified index, trains and checks the calibration artifact, then uses GitHub OIDC to push the image to Artifact Registry. The [rollout script](deploy/k8s/rollout.sh) deploys by image digest, waits for readiness, verifies the calibration ID and requests a real score. A failed rollout or smoke test restores the previous image. The Vercel frontend has a [separate promotion step](docs/ms5/operations.md#vercel-frontend).

The first production deployment used Cloud Build and the rollout script directly. [Main branch workflow runs](https://github.com/dwcqwcqw/AC215_Stepwise/actions/workflows/ms5.yml?query=branch%3Amain) record the automated releases. To check a deployed version, run `python3 -m scripts.ms5_live` after generating the local calibration artifact. This sends the bundled sample through the public site and uses billable model calls.

### 5. Retrain and evaluate the scoring layer

1. **Prepare features.** The [feature builder](scripts/ms5_features.py) verifies the pinned Writing9 file, shuffles it before sampling to avoid source-order bias, filters Task 2 essays and scores them using the frozen MoE. We committed [anonymous feature rows](data/ms5/features.jsonl) containing hashes, model outputs and reference labels. The [refresh procedure](docs/ms5/operations.md#refresh-the-learning-data) runs separately when raw data changes. We do not train on live user drafts.
2. **Split and train.** Each workflow run checks for invalid scores, duplicate essays and overlapping registered prompt hashes. A deterministic question hash keeps each question in a single partition. We fit one ridge regression per criterion on 256 essays. Each adjustment is limited to one band and rounded to the nearest half band. New feature rows or code changes trigger retraining on push. The 4,096-essay ModernBERT encoder remains frozen.
3. **Evaluate before release.** The [validation gate](shared/calibration.py) checks the checkpoint, finite coefficients, positive slopes and minimum partition sizes of 256 training and 128 evaluation essays. A failed check blocks publication. The per-criterion ceiling prevents one weak dimension from being hidden by the average.

| Release metric | Required | Observed |
| --- | ---: | ---: |
| Macro MAE | ≤ 1.20 bands | 1.087 |
| Macro MAE compared with the frozen scorer | ≤ 1.169 on this evaluation set | 1.087 |
| Highest criterion MAE | ≤ 1.50 bands | 1.281 for grammar |

### Known limitations

Writing9 labels are third-party estimates. The 128-essay release check is reused and differs from the earlier MS3 blind evaluation. Neither provides an official IELTS score. Local Compose uses the original checkpoint without the production calibration file. Cold starts, Vertex AI quotas and long inputs can delay or interrupt feedback. Save your draft before leaving the page. The cluster and load balancer incur charges while provisioned.

## Milestone 4

Milestone 4 packages Stepwise as a locally runnable IELTS Writing Task 2 application. The browser talks to a local FastAPI service, the evaluated ModernBERT MoE checkpoint runs on the CPU, and Qdrant serves official IELTS rubric evidence. An authorized Vertex AI project enables Gemini-written feedback and reference essays. The implementation and evidence below follow the [AC215 Milestone 4 requirements](https://harvard-iacs.github.io/2026-AC215/milestone4/).

### 1. Application design and code organization

The [application design document](docs/ms4/design.md) includes the [MS2 wireframe](docs/wireframe.md), historical interface screenshots, and how the design evolved from MS1. It traces the learner journey from **Your Draft** through **Feedback**, **Your Goals**, and **Model Essay**. It also includes the solution and technical architecture, a data-flow diagram, a sequence diagram for submitting a draft, and the API contracts.

```mermaid
flowchart LR
    Browser <-->|Same-origin HTTP and NDJSON| Web["Web gateway"]
    Web <--> API["FastAPI"]
    API <--> Scorer["ModernBERT MoE on CPU"]
    API <--> Qdrant["Qdrant rubric index"]
    API <-->|When configured| Gemini["Gemini on Vertex AI"]
    PDFs["Official IELTS PDFs"] --> Pipeline["Ingest, chunk, embed"] --> Qdrant
    HF["Pinned model and tokenizer"] --> Scorer
```

The ingestion pipeline checks the SHA-256 of two official IELTS PDFs, extracts band descriptors and subcriteria, and uses FastEmbed to create the **359-point Qdrant index**. The scorer bootstrap downloads the evaluated MoE checkpoint and checks the weights and tokenizer against the pinned release. A separate Python worker holds the PyTorch and Transformers dependencies. The API sends the scorer only the essay question and text, including when scoring a generated reference essay. [Source lock](data/sources.lock.json) · [Pinned Hugging Face release](https://huggingface.co/Baileyy/stepwise-ielts-modernbert-moe/tree/a717d7902963f5f6a38a724e2decd629f7181b23)

| Code | Responsibility |
| --- | --- |
| [`services/web`](services/web) | Browser UI, loading and result states, and the same-origin streaming gateway |
| [`services/api`](services/api) and [`shared`](shared) | Request validation, HTTP and streaming contracts, retrieval, scoring orchestration, and Vertex AI integration |
| [`services/ingest`](services/ingest), [`services/chunk`](services/chunk), and [`services/index`](services/index) | Reproducible preparation of the official rubric index |
| [`ms3`](ms3) | Model training and evaluation, release validation, and CPU scoring |
| [`tests`](tests) and [current CI workflow](.github/workflows/ms5.yml) | Unit, integration, and browser tests, plus CI automation |

### 2. Local setup, frontend, and API

You need Docker with Compose v2 (Docker Desktop on macOS and Windows). Allocate at least 6 GB of RAM to Docker and allow outbound HTTPS for the initial downloads.

- **macOS and Linux:** `make run` also uses make, Bash, and Python 3.
- **Windows:** `.\scripts\run.cmd` uses PowerShell. The score check (`python -m scripts.verify --score-only`) also needs Python 3.

From the repository root, run one command.

```bash
make run
```

On Windows, run it from PowerShell or Command Prompt:

```powershell
.\scripts\run.cmd
```

`.\scripts\stop.cmd` replaces `make stop`, and `python -m scripts.verify --score-only` replaces `make verify-score`.

[Docker Compose](compose.yaml) builds the images, starts Qdrant, and runs the ingest, chunk, and index jobs in order. The API starts after indexing succeeds and prepares the pinned MoE release in its model volume. The browser service waits for API readiness. The first launch downloads about 600 MB of model weights, and subsequent launches reuse the cached checkpoint.

- **Frontend at [localhost:8080](http://localhost:8080).** Choose **Try a sample draft**, then **Score my writing**. The browser displays Task Response, Coherence and Cohesion, Lexical Resource, Grammatical Range and Accuracy, and the rounded overall Task 2 estimate. Local scoring requires neither Google credentials nor a GPU.
- **Full writing workflow.** Configure an authorized Vertex AI project using the [setup guide](docs/setup.md#enable-written-feedback-and-reference-essays), then use the same `make run` command. Review the four scores with official citations and suggested edits, choose a target range, and generate a downloadable reference essay. Gemini writes the essay with the target as guidance. Local MoE independently scores each generated version, and the API allows one revision if the result is outside the chosen range. The browser shows progress during requests and keeps the draft or goals available after a failure.
- **API docs at [localhost:8000/docs](http://localhost:8000/docs).** Use `make verify-score` for a real score through the browser gateway. Use `make logs` to inspect services and `make stop` to stop the stack.

| API route | Input | What the app receives |
| --- | --- | --- |
| `GET /health` and `GET /ready` | None | Process status or readiness of the rubric index and scorer |
| `POST /api/research-score` | `prompt` and `essay` | Four criterion scores, overall estimate, and checkpoint provenance |
| `POST /api/retrieve` | `query`, `criterion`, `target_band`, and optional `top_k` | Matching official rubric entries |
| `POST /api/feedback/stream` | `prompt` and `essay` | Progress followed by scores, exact draft excerpts, recommendations, and citations |
| `POST /api/model-essay/stream` | `prompt`, `source_essay`, `target_band`, and optional `target_range`, `position`, and `ideas` | Progress followed by the final reference essay, independent scores, and revision history |

The streaming routes return newline-delimited JSON with progress events and a final result or error. Invalid requests return HTTP 422. Native form validation and API validation handle empty drafts and invalid requests. The API also returns 422, with a plain message, when the question or essay is not readable English, such as keyboard mashing, placeholder text, or another language. The check runs before the scorer or Gemini is called, because the MoE returns four bands for any input. It measures the share of common English words and was calibrated on the 8,049 MS3 essays. [Readability check](shared/input_checks.py) · [Full API and streaming contracts](docs/ms4/design.md#api-contract)

**End-to-end evidence.** The browser walkthrough shows the local frontend and API running the draft, feedback, goals, and reference-essay flow with deterministic model and index responses. The separate Compose run uses the actual Qdrant index and MoE weights and includes a real score receipt and a browser screenshot. [Four-screen walkthrough](docs/ms4/evidence/README.md) · [Real scoring screenshot and receipt](https://github.com/dwcqwcqw/AC215_Stepwise/actions/runs/44900262309/artifacts/14705373820)

### 3. Continuous integration

The [archived MS4 workflow](https://github.com/dwcqwcqw/AC215_Stepwise/blob/milestone4/.github/workflows/ms4-ci.yml) ran two jobs on pushes and pull requests targeting `milestone4`. Ruff applies the full Pyflakes rules (`E9,F`) to the app code, scripts, and tests, which catches unused imports and variables. The `ms3` research code keeps the narrower syntax and undefined-name rules.

| Job | Automated checks and evidence |
| --- | --- |
| Lint, unit, integration, and browser tests | Runs Ruff and JavaScript syntax checks, checks the Windows launcher for syntax errors, builds the frontend, runs pytest and Node tests, enforces the backend coverage gate, and runs the Chromium workflow. Uploads coverage, browser screenshots, and failure traces. |
| Compose build and real local MoE | Builds and starts the stack from a clean checkout, verifies the rubric index and real local scorer, and checks that the results page shows the four actual scores. Uploads container logs, the scoring receipt, and a real browser screenshot. |

### 4. Automated testing and coverage

| Level | Tools | What is verified |
| --- | --- | --- |
| Unit | pytest and Node's built-in test runner | Request validation, the readable-English check, band rounding, evidence and citation checks, target-blind scoring, stream parsing, and retry behavior |
| Integration | FastAPI TestClient with deterministic provider and index responses | API and gateway contracts, fixed criterion scores, terminal stream behavior, invalid and unreadable inputs rejected before scoring, upstream outages, and rescoring the final reference essay |
| System | Playwright and Chromium | The learner can submit a draft, see feedback, choose a range, view and download the checked essay, and retry after a streamed error without losing the draft |
| Real inference smoke test | Docker Compose, a Python smoke client, and Playwright | The browser and web gateway round-trip to the real MoE model and display all four scores from the pinned checkpoint. The rubric contains 359 indexed points. |

The verified run reported **88.76% backend line coverage** across the API, web gateway, and shared backend modules. The historical MS4 gate was **50%**, and the Cobertura XML report is available in the `coverage-and-browser-evidence` artifact. The full writing browser tests use deterministic responses. The scoring smoke test uses the real checkpoint. [Verified run](https://github.com/dwcqwcqw/AC215_Stepwise/actions/runs/44900262309) · [Coverage and browser evidence](https://github.com/dwcqwcqw/AC215_Stepwise/actions/runs/44900262309/artifacts/14705207632)

**Live Vertex AI verification.** On November 21, 2026, `make verify` passed through the local Compose gateway with Gemini 3.8 Flash. The check validated feedback scores and citations against the bundled sample, generated and checked two reference drafts, and reproduced all four final scores in a separate local MoE request. [Live verification receipt](docs/ms4/evidence/live-vertex-verification.json)

### 5. Reproduce the tests

Install Python 3.12, uv, Node 22, and npm in addition to the Docker setup. Then run `npm ci` to install JavaScript dependencies and `npx playwright install chromium` to install the test browser.

| Command | Purpose |
| --- | --- |
| `make lint` and `npm run build` | Run the same source checks and frontend build as CI |
| `make test` | Run Python and JavaScript unit tests and API/gateway integration tests |
| `make coverage` | Enforce the current 70% backend gate and write `runtime/coverage.xml` |
| `make test-system` | Run the full browser flow and its failure-and-retry case |
| `make run`, then `make verify-score` and `make test-system-local` | Test actual local inference by HTTP and from Chromium. Run this in the local scoring mode. |
| `make verify` | Verify real Gemini feedback, reference generation, and rescoring with an authorized Vertex project. This makes billable inference calls. |

The [test guide](docs/ms4/testing.md) explains the test boundaries, how to reproduce the screenshots, and where the verification receipts and Playwright traces are saved.

### TF presentation and submission

The seven-slide [presentation](docs/ms4/Stepwise_MS4_Presentation.pdf) and [15-minute team walkthrough](docs/ms4/presentation.md) cover the application, design decisions, architecture, tests, and a live demo. MS5 covers full cloud deployment, scaling, and deployment on merge. Submit the full commit SHA of the final team `milestone4` branch in Canvas. [AC215 submission and presentation instructions](https://harvard-iacs.github.io/2026-AC215/milestone4/#submission-instructions)

## Milestone 3 changes

[Detailed methods and cloud receipts](docs/ms3/matched-cloud/README.md) · [W&B training](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [W&B evaluation](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/m4096b72)

Milestone 2 shipped an essay coach backed by Gemini and an official rubric index. This submission adds a fine-tuned numeric scorer, paired model evaluation, automated Vertex AI training, and a production release with request logging. The application uses ModernBERT MoE for numeric scores and Gemini for rubric-grounded feedback and reference writing.

| Course requirement | Implementation and evidence |
| --- | --- |
| Experiment tracking and cloud training | [Vertex job and W&B training run](docs/ms3/matched-cloud/README.md#google-cloud-training), [training configuration and commands](docs/ms3/matched-cloud/operations.md#train-on-vertex-ai) |
| Serverless deployment | [Cloud Run configuration, verification, and redeploy commands](docs/ms3/matched-cloud/operations.md#redeploy-the-current-range-enabled-product), [production release receipt](docs/ms3/matched-cloud/serving-release.json) |
| Automated ML workflow | [Run the Vertex AI Pipeline](#automated-vertex-ai-pipeline), [successful Pipeline execution](docs/ms3/evidence/formal-pipeline-succeeded-detail.jpg) |
| Production monitoring | [What is monitored and how to access it](#production-monitoring) |
| Working and tested API | [Public API and example requests](#public-api), [test commands](#verification) |

[Public MoE checkpoint](https://huggingface.co/Baileyy/stepwise-ielts-modernbert-moe) · [Public Qwen adapter and numeric head](https://huggingface.co/Baileyy/stepwise-ielts-qwen3.5-0.8b-lora) · [Presentation](docs/ms3/slides/Stepwise_MS3_Presentation.pptx)

## 1. Data and split sizes

The source is a [pinned Writing9 snapshot](data/ms3/matched/source-lock.json). Each eligible essay has its question, essay text, and four Writing9 site scores: **TR** (Task Response), **CC** (Coherence and Cohesion), **LR** (Lexical Resource), and **GRA** (Grammatical Range and Accuracy). We exclude the synthetic Band 9 split because it lacks the four criterion labels. Versioned manifests pin record IDs, question families, and hashes. No essay ID or registered question family crosses the training, validation, and held-out splits.

| Stage | Number of essays | What the data was used for |
| --- | ---: | --- |
| Train Qwen and the larger MoE | 4,096 | Both use the same Writing9 essay IDs. Qwen fits a numeric head over all 4,096 before adapting the last attention layer on a 256-essay subset. The larger MoE uses all 4,096 in both training stages. |
| Validate checkpoints | 256 | Shared development essays for model selection. The same essays were not counted as test results. |
| Lock and score the blind set | 72 | One essay per distinct question family; 24 per predefined grammar stratum. Each trained scorer returned all 72 scores. |
| Compare all four scorers | 70 | Each Gemini arm returned 71 results and missed a different essay. We use only essays with complete scores from all four systems. |

[Original blind-set selection scripts and provenance](ms3/blind_selection/README.md) · [Locked 72-essay registry](data/ms3/matched/blind-registry.json) · [Selection lock and criteria](data/ms3/matched/blind-lock.json).

The paired comparison therefore includes **280 criterion scores per model**. The same prompt and essay are used for every system. Reference scores are unavailable to the models during inference. The two Gemini arms use the same fixed scoring configuration; the RAG arm additionally receives retrieved official rubric evidence. Writing9 labels are site ratings and were not independently verified by IELTS examiners.

## 2. Training and checkpoint selection

**Qwen3.5 0.8B LoRA.** We fit a four-score numeric head from pooled essay and final-token features on 4,096 essays. We then adapted the last full-attention query and value projections using rank-8 LoRA (alpha 16), with an effective batch size of 8, adapter learning rate 0.0002, and head learning rate 0.00001. The adapter run was capped at 32 steps on a 256-essay subset of the training data. Step **16** was selected by validation MAE (**1.247**). The frozen checkpoint was replayed for this comparison and reproduced the saved aggregate to the reported precision. [Training recipe and provenance](docs/ms3/writing9-scale-20261103/README.md) · [Qwen training code](ms3/qwen_numeric.py).

### Qwen training in W&B

![W&B training loss and gradient norm for the Qwen adapter](docs/ms3/writing9-scale-20261103/wandb-training-monitoring.png)

*Saved W&B screenshot: 32 logged adapter steps. Training loss is the optimization objective, not an accuracy percentage; gradient norm helps monitor update stability.*

![W&B development MAE at steps 0, 16, and 32](docs/ms3/writing9-scale-20261103/wandb-validation-monitoring.png)

*Saved W&B screenshot: development MAE was 1.256 at step 0, 1.247 at step 16 and 1.275 at step 32. Step 16 was selected before evaluation on the held-out essays.* [W&B Qwen run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fej4n179) · [Recorded history](docs/ms3/writing9-scale-20261103/wandb-fej4n179-history-check.json).

### ModernBERT MoE training

**ModernBERT MoE.** We trained a fresh head from the pinned `answerdotai/ModernBERT-base`, without importing an existing IELTS scoring head. The encoder reads the question and essay as a text pair. We mean-pool the contextual vectors for essay tokens. Each criterion learns its own mixture of four shared experts and predicts one half-band score.

| Training phase | Data | Configuration | Selected checkpoint |
| --- | --- | --- | --- |
| 1. Freeze encoder and train head | 4,096 training / 256 validation | 12 epochs, AdamW, head learning rate 0.001 | Head epoch 12 |
| 2. Unfreeze encoder and train jointly | Same 4,096 / 256 | 3 epochs, encoder learning rate 0.00001, head learning rate 0.00008, microbatch 4, effective batch 16, mixed precision | Joint epoch 2 |

Weighted Smooth L1 loss gives grammar 1.5× weight and increases weights by 1.25× on criterion references below 7.5. At each epoch, we measured validation error overall, by criterion, and by band. The selection metric is the mean of overall, grammar, low-band, and middle-band MAE. We kept the checkpoint with the lowest value of that metric. Joint epoch 3 had slightly lower overall MAE. Epoch 2 won on the registered selection metric. The [Vertex training job](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8973786822949732352?project=stepwise-ac215-20261010) completed all 15 epochs in 16 minutes and 6 seconds and verified that the encoder weights changed. A [separate Vertex job](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8737207105024425984?project=stepwise-ac215-20261010) then scored the held-out essays with the frozen checkpoint.

| Selected checkpoint | Overall MAE | TR | CC | LR | GRA | Low | Middle | High | Selection metric |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Head epoch 12 | 1.249 | 1.160 | 1.285 | 1.203 | 1.348 | 1.161 | **0.705** | 1.926 | 1.115 |
| Joint epoch 2 | **1.149** | **1.129** | **1.277** | **0.998** | **1.193** | **1.141** | 0.752 | **1.583** | **1.059** |

![Joint fine-tuning loss and validation selection metric](docs/ms3/matched-cloud/moe-joint-training.png)

*The three joint epochs logged training loss of 0.757, 0.656 and 0.574. The validation selection metric reached its lowest value, 1.059, at epoch 2; that checkpoint was selected even though training loss continued to fall. Reproduced from the recorded epoch history and checked against the W&B run.*

![Validation curves across 12 head epochs and three joint epochs](docs/ms3/matched-cloud/moe-4096-validation-curves.png)

*Figure 1. Validation error across both training phases, measured on the same 256 essays. Fine-tuning improved overall and grammar MAE at the selected checkpoint; middle-band MAE increased.* [Epoch data](docs/ms3/matched-cloud/moe-4096-validation-history.json) · [Training receipt](docs/ms3/matched-cloud/moe-4096-training-receipt.json) · [MoE training code](ms3/modernbert_moe.py).

![MoE validation error for grammar and reference band groups](docs/ms3/matched-cloud/moe-validation-focus.png)

*MoE epoch metrics reconstructed from the recorded training history: the dashed lines mark selected checkpoints. These are validation curves, not W&B screenshots.* [W&B MoE run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [Epoch history](docs/ms3/matched-cloud/moe-4096-validation-history.json).


[Grammar, low-band and middle-band validation curves](docs/ms3/matched-cloud/moe-validation-focus.png) · [Qwen loss and gradient screenshot](docs/ms3/writing9-scale-20261103/wandb-training-monitoring.png) · [Qwen validation screenshot](docs/ms3/writing9-scale-20261103/wandb-validation-monitoring.png).

## 3. Blind evaluation on 72 registered essays

MAE is the mean absolute difference between predicted and Writing9 reference bands. The overall value averages error across all four criteria. Lower is better. Every number in the table uses the same **70 complete essays**.

| Model | Overall MAE ↓ | TR ↓ | CC ↓ | LR ↓ | GRA ↓ | Low ≤5.5 ↓ | Middle 6–7 ↓ | High ≥7.5 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ModernBERT MoE** | **1.079** | **1.086** | 1.100 | **1.000** | **1.129** | 1.203 | **0.682** | **1.690** |
| Qwen3.5 0.8B LoRA | 1.227 | 1.179 | 1.014 | 1.300 | 1.414 | 1.530 | 0.702 | 1.793 |
| Gemini 3.8 Flash + RAG | 1.400 | 1.236 | 1.107 | 1.407 | 1.850 | **1.054** | 0.971 | 2.897 |
| Gemini 3.8 Flash without RAG | 1.436 | 1.271 | 1.157 | 1.479 | 1.836 | 1.243 | 0.988 | 2.707 |

![Overall scoring error on the same 70 essays](docs/ms3/matched-cloud/matched-blind-overall.png)

*Figure 2. The 4,096-essay MoE reduced overall MAE by 23.0% versus Gemini + RAG and 24.9% versus Gemini without RAG.*

![Four separate panels for TR, CC, LR, and GRA](docs/ms3/matched-cloud/matched-blind-criteria.png)

*Figure 3. The MoE had the lowest error for Task Response, Lexical Resource and Grammar. Qwen remained better for Coherence and Cohesion.*

![Model errors for low, middle and high reference scores](docs/ms3/matched-cloud/matched-blind-bands.png)

*Figure 4. The 280 reference ratings comprise 101 low, 121 middle and 58 high ratings. These are criterion counts, not essay counts. The larger MoE led in the middle and high groups, while Gemini + RAG remained best in the low group. High-band errors remain large even for the best model.*

| Baseline compared with MoE | Overall MAE reduction (95% CI) | Grammar MAE reduction (95% CI) |
| --- | ---: | ---: |
| Qwen3.5 0.8B LoRA | 0.148 [0.036, 0.263] | 0.286 [0.100, 0.479] |
| Gemini 3.8 Flash + RAG | 0.321 [0.173, 0.466] | 0.721 [0.450, 0.986] |
| Gemini 3.8 Flash without RAG | 0.357 [0.221, 0.491] | 0.707 [0.450, 0.950] |

![Paired MAE reductions with 95% bootstrap confidence intervals](docs/ms3/matched-cloud/matched-blind-intervals.png)

*Figure 5. Positive values favor the larger MoE. Intervals use 20,000 paired bootstrap resamples of the 70 common question families.*

The selected MoE beat both Gemini configurations on Writing9 label agreement overall and in grammar on this cohort. The new MoE’s lead over Gemini + RAG is **0.321 bands overall** and **0.721 in grammar**; it trails by **0.149 bands** in the low group. RAG improved Gemini’s overall point estimate by 0.036, but that paired interval crosses zero. The larger MoE is our candidate for numeric scoring because it leads on the registered overall metric and both paired Gemini comparisons clear zero.

These results measure agreement with third-party labels on a stratified sample. The benchmark has 70 complete essays, was reused across development rounds, and cannot establish generalization to independently examiner-rated essays. The two fine-tuned scorers share a data split, but the adaptation schedules differ, so this is a comparison of the trained systems. The results also do not measure the quality of Gemini’s feedback or the improvement in a learner’s next essay. [Complete scores, coverage and interval estimates](docs/ms3/matched-cloud/final-matched-comparison.json).

## 4. Product experience: from draft to checked reference essay

The four tabs share one writing workspace. The learner can move between them while keeping their essay and feedback in context.

1. **Your Draft.** Enter the Task 2 question and essay. The review action sends them to the scoring and feedback pipeline.
2. **Feedback.** ModernBERT MoE assigns the four criterion scores and an estimated overall band. Gemini explains those fixed scores against official IELTS guidance, with an overall assessment, evidence from the essay, and concrete revision examples for each criterion.
3. **Your Goals.** Choose **5.5–6.5**, **6.5–7.5**, or **7.5+**, and optionally specify a position or ideas. Both endpoints are inclusive; 7.5+ covers 7.5–9.0. The midpoint (6.0, 7.0 or 8.0) is used as the criterion profile for writing guidance.
4. **Model Essay.** Gemini writes a reference essay based on the learner's ideas. MoE scores the question and new essay independently without seeing the target. If the rounded overall estimate is outside the chosen range, Gemini revises once using the four scores and rubric evidence, and MoE checks again. If the second estimate is still outside the range, the app asks the learner to retry rather than presenting it as in-range. The final checked overall band is highlighted above the four criterion scores. The essay and its commentary appear side by side; selecting an underlined strength or improvement links to its corresponding comment.

The range is checked against the **model's estimated overall band**, not an official examiner's mark; generation cannot guarantee an official result.

```mermaid
flowchart LR
  A[Question and learner essay] --> B[MoE scores four criteria]
  A --> C[Gemini explains scores with rubric]
  B --> C
  C --> D[Select target range and ideas]
  D --> E[Gemini writes reference essay]
  E --> F[MoE scores without seeing target]
  F -->|Outside range| G[Gemini revises once]
  G --> H[MoE checks revision]
  F -->|In range| I[Show final essay and scores]
  H -->|In range| I
  H -->|Outside range| J[Show estimate and ask to retry]
```

### Serving and verification

The MS3 release used Cloud Run revision `stepwise-api-range-8914089`, with the same evaluated MoE checkpoint, behind the Vercel gateway. The preceding MoE release passed the complete original-essay, feedback, reference-essay and target-blind rescoring flow; its [historical release receipt](docs/ms3/matched-cloud/serving-release.json) describes that earlier revision.

For the range update, a real private-preview request for **5.5–6.5** produced a first independent estimate of **7.0**. After one revision, the independent estimate was **6.5**, within the selected range. This is one integration check, not a study of success rates across all ranges. [Range verification receipt](docs/ms3/matched-cloud/range-verification.json) · [Range and failure-path tests](tests/unit/test_qwen_flow.py).

Vercel hosts the interface and same-origin gateway. In MS5 a short-lived project identity invokes the private Cloud Run proxy, which forwards requests to GKE. The GKE pods serve the calibrated MoE, retrieve evidence from 359 rubric entries and call Vertex AI for writing.

## Public API

The public gateway is `https://stepwise-one.vercel.app`. It forwards the public routes to the private Cloud Run service. The scoring and readiness endpoints work without a Google Cloud login.

| Endpoint | Request | Response |
| --- | --- | --- |
| `GET /api/ready` | No body | Service readiness, scorer format, and official rubric index details |
| `POST /api/research-score` | JSON with `prompt` and `essay` strings | Four half-band scores under `scores.TR`, `scores.CC`, `scores.LR`, and `scores.GRA`, plus model revision, checkpoint hash, training run, and scoring latency |
| `POST /api/feedback/stream` | The same `prompt` and `essay` | NDJSON progress events followed by fixed MoE scores and Gemini feedback grounded in the rubric |
| `POST /api/model-essay/stream` | `prompt`, `source_essay`, `target_band`, and `target_range` with optional `position` and `ideas` | NDJSON progress events followed by the final checked essay, MoE scores, and revision history |

Use the original demo essay shipped with the repository.

```sh
curl --fail-with-body --show-error --include \
  --max-time 120 https://stepwise-one.vercel.app/api/research-score \
  -H 'Content-Type: application/json' \
  --data-binary @data/ms3/demo-request.json
```

A scoring response returns `mode: modernbert_moe_finetuned`, `training_run_id: z6r59g8o`, and `X-Request-ID`. The request ID also appears in Cloud Logging. [Successful public request](docs/ms3/matched-cloud/evidence/production-scoring-smoke.json). Invalid JSON fields or an input that exceeds the scorer's 1,024-token limit return 422. Service and model failures can return 503. The first request after scale-to-zero may take longer while the runtime loads the model. The two November 8 scoring checks took about 37 and 32 seconds and returned the same four scores. [Product route examples and response contracts](docs/ms3/matched-cloud/operations.md#product-api-examples).

![Cloud Shell curl request and live scoring API response](docs/ms3/matched-cloud/evidence/api-request-response.jpg)

*Current public API check from Cloud Shell: the repository demo essay produced HTTP 200, four MoE scores, the training run ID and a request ID. The JSON shown is a selected subset of the response, formatted with `jq`.*

![Current production feedback showing the overall band, four criterion scores, and detailed feedback](docs/ms3/matched-cloud/evidence/production-feedback-current.jpg)

*Current Stepwise feedback screen showing the overall estimate, four MoE criterion scores, and rubric-grounded feedback.*

## Production monitoring

GKE sends structured application logs to **Cloud Logging**. The FastAPI middleware emits an `http_request_completed` event with the route template, method, HTTP status, request ID, response completion, and elapsed milliseconds. The log marks HTTP errors and uses ERROR severity for application responses at 500 or above. The duration includes backend request processing and covers the full response for streaming routes. The API's `latency_ms` reports scoring time from the scorer. Logs omit essay content, request bodies, authorization headers, and query strings. [Request middleware](shared/monitoring.py).

| What to check | Where to look |
| --- | --- |
| Request volume, HTTP error rate, and latency | Cloud Run service **Metrics**, filtered to `stepwise-api` in `us-central1` |
| An individual response | Cloud Logging **Logs Explorer**, filtered by `jsonPayload.request_id` from the response's `X-Request-ID` |
| A platform error before FastAPI responds | Cloud Run request or system logs for the same time and revision, filtered by `httpRequest.status >= 500` or severity |
| A public gateway error | Vercel **Runtime Logs**, filtered by `/api/research-score`, timestamp, and the response's `X-Vercel-ID` if present |
| A failed streamed assessment | The terminal NDJSON event has `type: error`. Check backend error logs and the associated request ID. HTTP 200 only confirms the stream opened. |
| Training progress and model selection | W&B records epoch metrics and the selected checkpoint. Vertex AI shows job state and worker logs. |

Open the Stepwise project in [Cloud Logging](https://console.cloud.google.com/logs/query?project=stepwise-ac215-20261010) and select the `_Default` bucket view in `us-east4` if the project-wide scope is unavailable. The region of the log bucket differs from the Cloud Run service region. Paste this filter and set a time range that includes the request.

```text
resource.type="k8s_container"
resource.labels.cluster_name="stepwise-ms5"
resource.labels.namespace_name="stepwise"
jsonPayload.event="http_request_completed"
```

Add `jsonPayload.request_id="YOUR_REQUEST_ID"` to trace a response. From an authorized Google Cloud session, use the same filter with gcloud.

```sh
REQUEST_ID=replace-with-the-X-Request-ID-value
gcloud logging read \
  "resource.type=k8s_container AND resource.labels.cluster_name=stepwise-ms5 AND resource.labels.namespace_name=stepwise AND jsonPayload.event=http_request_completed AND jsonPayload.request_id=$REQUEST_ID" \
  --project=stepwise-ac215-20261010 --location=us-east4 \
  --bucket=_Default --view=_AllLogs --freshness=1d --limit=10 --format=json
```

The team uses the service's built-in request, error, and latency metrics and investigates failed requests by ID. Access to private Cloud Logs follows the project's existing IAM roles. The public API and repository evidence are available to the teaching staff through the links above. [Cloud Run Metrics](https://console.cloud.google.com/run/detail/us-central1/stepwise-api/metrics?project=stepwise-ac215-20261010) · [Cloud Run logging documentation](https://cloud.google.com/run/docs/logging) · [Recorded request log from the earlier Qwen release](docs/ms3/public-request-log.json).

## MS3 Vertex AI training pipeline

The MS3 workflow ran the Qwen experiment `stepwise-ms3-formal-20261031-f-subset`. The Vertex Pipeline launches one Custom Training task. Its container checks the pinned source, prepares disjoint splits, trains the LoRA model, evaluates the same frozen test IDs before and after adaptation, logs to W&B, and stores artifacts in Cloud Storage. The current MoE and matched blind evaluation ran as separate Vertex Custom Jobs.

```sh
MS3_TRAIN_IMAGE=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:5faef7e28cf12f6040d5cc5568b687e0fc96a0c01ec755effe286d0b1794f40d
python3 -m ms3.launch_pipeline \
  --run stepwise-ms3-reproduce-1 --image "$MS3_TRAIN_IMAGE" \
  --config ms3/config-subset.json --batch-size 4 --strategy SPOT --region us-central1 \
  --machine-type a2-highgpu-1g --accelerator-type NVIDIA_TESLA_A100 --hours 1.5 --max-pending-seconds 1800
```

[Pipeline source](ms3/pipeline.py) · [Full prerequisites and monitoring commands](ms3/README.md#automated-qwen-pipeline) · [Successful Pipeline execution](docs/ms3/evidence/formal-pipeline-succeeded-detail.jpg).

## Verification

- Reproduce model training and redeployment with the [operations runbook](docs/ms3/matched-cloud/operations.md). Rebuild and compare the dataset and held-out metrics using the [experiment instructions](docs/ms3/matched-cloud/README.md).
- Run `make test` after [local setup](docs/setup.md) and `npm ci && npm test` for the gateway and stream client. The scoring API, score attribution, and release checks have focused tests in [`tests/unit/test_research_scorer.py`](tests/unit/test_research_scorer.py), [`tests/unit/test_qwen_flow.py`](tests/unit/test_qwen_flow.py), and [`tests/unit/test_deployment.py`](tests/unit/test_deployment.py).
- Open the [W&B training run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) for MoE training. The [saved Qwen W&B screenshot](docs/ms3/writing9-scale-20261103/wandb-validation-monitoring.png) shows step selection for the Qwen adapter. The [production release receipt](docs/ms3/matched-cloud/serving-release.json) records the earlier MoE release, and the [range verification receipt](docs/ms3/matched-cloud/range-verification.json) records the newer range check.

Earlier training and deployment results are preserved in the [original milestone report](docs/ms3/report.md), the [Writing9 follow-up](docs/ms3/writing9-diverse-20261102/results.md), and the [Milestone 2 branch](https://github.com/dwcqwcqw/AC215_Stepwise/tree/milestone2). They used different evaluation cohorts and should not be combined with the paired results above.

AC215 · Bei Li, Ernest Ferdian, Dimitris Pipinis, and Xiahui Huang
