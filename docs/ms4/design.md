# Stepwise application design

Stepwise helps a learner review an IELTS Writing Task 2 draft and see how a reference essay develops the same ideas. ModernBERT MoE estimates four criterion bands. Gemini interprets those estimates using official IELTS sources and writes the reference essay. The same MoE independently estimates the reference essay's bands before Stepwise returns it.

## Interface and user flows

The [MS2 interaction wireframe](../wireframe.md) describes the original four screens. The [MS2 report](../Stepwise_MS2_Report.pdf) documents the design and the changes from MS1.

The original mockups show the learner's path through the four screens and the loading states.

| Draft | Feedback | Goals | Model Essay |
| --- | --- | --- | --- |
| ![Draft mockup](../wireframe%20image/01-draft.png) | ![Feedback mockup](../wireframe%20image/02-feedback.png) | ![Goals mockup](../wireframe%20image/03-goals.png) | ![Model Essay mockup](../wireframe%20image/04-model-essay.png) |

[Reviewing state](../wireframe%20image/01b-reviewing.png) · [Writing the reference essay](../wireframe%20image/03b-writing-essay.png)

These two saved MS2 interface views show how the design was implemented.

| MS2 draft editor | MS2 criterion feedback |
| --- | --- |
| ![MS2 draft workspace](../evidence/app-draft.png) | ![MS2 criterion cards](../evidence/app-feedback.png) |

| Screen | Main action | What to show in the demo |
| --- | --- | --- |
| Draft | Paste a question and essay or load the built-in sample | Word count, progress, and a draft preserved on retry |
| Feedback | Select a criterion and inspect a recommendation | Four criterion estimates, a rounded Task 2 estimate, verbatim quotes, suggested rewrites, and official citations |
| Goals | Choose a target range and optionally supply a position or ideas | Original ideas remain the default. The generation target is kept out of the scorer. |
| Model Essay | Review or download the final reference essay | Final checked band, selected range, linked feedback, plain-text download |
| Local scores | Run the same checkpoint without Google authorization | Round-trip from the browser to the real local scorer and four scores. Vertex setup enables the full flow. |

## Solution and technical architecture

```mermaid
flowchart LR
    B["Browser"] <--> W["FastAPI web gateway<br/>HTML, CSS, JavaScript and NDJSON"]
    W <-->|"Compose network"| A["FastAPI application<br/>Pydantic and orchestration"]
    A <-->|"question and essay only"| M["Separate CPU Python worker<br/>PyTorch, Transformers, ModernBERT MoE"]
    A <-->|"rubric retrieval"| Q["Qdrant"]
    A <-->|"evidence and structured generation"| G["Gemini on Vertex AI"]
    H["Pinned public Hugging Face checkpoint"] --> M
    P["Official IELTS PDFs"] --> I["Ingest, chunk and embed"]
    I --> Q
```

Compose prepares the rubric index and the hash-verified checkpoint before the web gateway becomes ready. The API runs FastEmbed and the Qdrant client. The separate scorer virtual environment holds the CPU PyTorch and Transformers dependency set. The subprocess accepts a prompt and essay via its private stdin/stdout protocol. Qdrant has no host port. The web gateway streams API events to the same browser origin. A read-only token mount connects the API to Vertex when configured. [Checkpoint and tokenizer files](https://huggingface.co/Baileyy/stepwise-ielts-modernbert-moe/tree/a717d7902963f5f6a38a724e2decd629f7181b23)

## Data flow

```mermaid
flowchart TD
    PS["Locked official PDF sources"] --> PA["Fetch and verify SHA-256"]
    PA --> C["Parse band descriptors and 20 subcriteria"]
    C --> E["FastEmbed BAAI/bge-small-en-v1.5"]
    E --> Q["359 Qdrant points"]
    HF["Pinned public weights and tokenizer"] --> V["Verify selected release and checksum"]
    V --> S["Load ModernBERT MoE on CPU"]
    L["Learner question and essay"] --> S
    S --> F["Four half-band estimates"]
    Q --> G["Gemini explanation and generation"]
    F --> G
    L --> G
    G --> X["API resolves exact quotes and official citations"]
    G --> R["Generated reference draft"]
    R --> S
    F --> B["Local scores view"]
    X --> B2["Feedback and model-essay views"]
```

Startup caches PDFs, chunks, embedding weights, vectors and the checkpoint. Learner text is used for the current request. With Vertex configured, the API passes necessary text to the provider. The feedback client may reuse a verified result for identical input within the current tab. Request logs carry an ID, route and timing. The MS3 training set and training jobs are outside the runtime data path.

## Sequence for scoring and reviewing an original draft

```mermaid
sequenceDiagram
    actor Learner
    participant Web as Browser and web gateway
    participant API as FastAPI
    participant MoE as CPU scorer
    participant Q as Qdrant
    participant G as Vertex Gemini
    Learner->>Web: Enter question and submit draft
    alt Local scoring
        Web->>API: POST /api/research-score
        API->>MoE: Question and essay
        MoE-->>API: Four scores and release provenance
        API-->>Web: Four scores and rounded overall estimate
    else Written feedback
        Web->>API: POST /api/feedback/stream
        API-->>Web: NDJSON accepted and progress
        API->>MoE: Question and essay
        MoE-->>API: Four fixed criterion scores
        API->>Q: Load official descriptors and subcriteria
        Q-->>API: Rubric and source locations
        API->>G: Essay, fixed scores, rubric and evidence IDs
        G-->>API: Structured commentary and IDs
        API-->>Web: Verified result or retryable stream error
    end
    Web-->>Learner: Scores and available feedback
```

Reference generation uses `POST /api/model-essay/stream`. The independent scorer receives only the question and newly generated draft. The application permits one substantive revision if the result is outside the selected range, rescoring the revised text before returning it. If it still misses the selected range, the API returns a recoverable error. The browser preserves goals for retry.

## API contract

| Method and API path | Input | Result |
| --- | --- | --- |
| `GET /health` | None | Process status |
| `GET /ready` | None | Index collection/count, scoring mode and release, generation configuration. The web gateway maps `GET /api/ready` here. |
| `POST /api/retrieve` | `query`, `criterion`, `target_band`, optional `top_k` | Matched rubric records |
| `POST /api/research-score` | `prompt`, `essay` | `scores` for TR, CC, LR, GRA, checkpoint provenance and numeric summary for MoE |
| `POST /api/feedback/stream` | `prompt`, `essay` | Progress then feedback with criterion cards, scores, quotes and citations |
| `POST /api/model-essay/stream` | `prompt`, `source_essay`, `target_band`, optional `target_range`, `position`, `ideas` | Progress then reference essay, checked score, revision history and commentary |

The corresponding feedback and model-essay paths without `/stream` return JSON. A stream contains newline-delimited `progress`, optional `heartbeat`, and one terminal `result` or `error`. Invalid request bodies return HTTP 422 before streaming. So does a question or essay that is not readable English: `shared/input_checks.py` rejects text with too few common English words before the scorer or Gemini is called. Providers and index failures produce a visible stream error or HTTP 503 on JSON routes. Intake constraints and schemas are available in [local OpenAPI docs](http://localhost:8000/docs).

## Repository organization

| Path | Responsibility |
| --- | --- |
| [`services/web`](../../services/web) | Browser assets and same-origin FastAPI gateway |
| [`services/api`](../../services/api) | REST/stream contracts, validation and scoring routes |
| [`shared`](../../shared) | Retrieval, assessment, MoE worker client, Gemini transport and progress |
| [`services/ingest`](../../services/ingest), [`services/chunk`](../../services/chunk), [`services/index`](../../services/index) | Build the rubric search index |
| [`ms3`](../../ms3) | Training, evaluation, release validation and scorer |
| [`tests`](../../tests), [MS4 CI](../../.github/workflows/ms4-ci.yml) | Unit, integration, browser and real checkpoint checks |

MS5 covers full cloud deployment, scaling and deploy-on-merge. MS4 packages the local services, automates validation and documents the contracts that the later deployment will use.
