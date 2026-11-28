# Run Stepwise locally

You need Docker with the Compose v2 plugin (Docker Desktop on macOS and Windows).

- **macOS and Linux:** `make run` also uses make, Bash, and Python 3, which most systems already have.
- **Windows:** `scripts\run.cmd` uses PowerShell, which comes with Windows. The score check (`python -m scripts.verify --score-only`) also needs Python 3.

Allow at least 6 GB of RAM for Docker, several GB of disk space, and outbound HTTPS access to the public sources in the [design](ms4/design.md). The images and CPU model work without a GPU.

```bash
git clone https://github.com/dwcqwcqw/AC215_Stepwise.git
cd AC215_Stepwise
make run
```

On Windows, run `scripts\run.cmd` from PowerShell or Command Prompt in the repository root instead. `scripts\stop.cmd` replaces `make stop`. To enable Gemini there, set the variables below with `$env:GOOGLE_CLOUD_PROJECT = "..."` (and the same for the others) before `scripts\run.cmd`.

Open [Stepwise](http://localhost:8080) and choose **Try a sample draft**, then **Score my writing**. The local MoE produces four Task 2 estimates and their rounded average. API docs are at [localhost:8000/docs](http://localhost:8000/docs).

On a fresh start, Compose builds the application images. The pipeline fetches the two pinned IELTS PDFs, parses and indexes the rubric, and downloads the approximately 600 MB [ModernBERT MoE checkpoint](https://huggingface.co/Baileyy/stepwise-ielts-modernbert-moe). The web service starts when the pipeline and API are ready. The first score request also loads the model into memory. No Google login, training corpus, GPU, or personal Hugging Face account is needed for local scoring.

## Enable written feedback and reference essays

Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and sign in once with an account authorized to call Vertex AI in your team's project. Billing and the Vertex AI API must already be enabled for that project. The existing Stepwise project can be used by authorized team members.

```bash
gcloud auth login
export GOOGLE_CLOUD_PROJECT=YOUR_AUTHORIZED_PROJECT
export GOOGLE_CLOUD_LOCATION=global
export GEMINI_MODEL=gemini-3.8-flash
make run
```

Non-secret Vertex settings can also be placed in an untracked Compose `.env` file. Select a Gemini model supported by your project and location. Reopen the local browser page and choose **Review my writing**. After feedback, select **Create a model essay**, choose a range and generate an example. The API sends the question and relevant essay text to Vertex AI for Gemini inference. It sends only question and essay to the local scorer, including for independent checks of generated drafts.

The launcher refreshes a short-lived token using the active gcloud account and keeps it up to date in a private, gitignored `runtime/auth` directory. Only the API container mounts the directory, read-only. The launcher and API never print the token. Stop the stack with `make stop` to remove the token and stop its refresher. Use the same project settings or Compose `.env` when stopping.

## Run and diagnose

| Command | What it does |
| --- | --- |
| `make run` | Build, start, and wait for the local web service. Startup makes no Gemini inference calls. |
| `make verify-score` | Verify official rubric readiness, real local inference, four valid criterion scores and checkpoint identity through the web gateway. |
| `make verify` | Run the score verification, live Gemini feedback and reference generation, and an independent rescore. This makes billable calls. |
| `make logs` | Print the pipeline and runtime logs. Use `docker compose logs api` or `docker compose ps -a` for targeted inspection. |
| `make evidence` | Capture logs and the existing live verification receipt after `make verify`. |
| `make stop` | Stop the local services and token refresher. Cache and rubric volumes remain available for restart. |

- If a port is in use, set `STEPWISE_WEB_PORT` or `STEPWISE_API_PORT` before launching. Use the same values for verification and stopping.
- If ingestion fails a source hash check, review the source change before updating the lock. An interrupted checkpoint download can be retried with `make run`.
- Vertex authorization failures require an active gcloud login and a role in the chosen project. Model and quota errors may require a supported `GEMINI_MODEL`, another approved location, or time for quota recovery.
- On a streamed request failure the browser keeps the draft or generation requirements available for retry.

[Architecture and API contracts](ms4/design.md) · [Automated tests and evidence](ms4/testing.md) · [AC215 milestone instructions](https://harvard-iacs.github.io/2026-AC215/milestone4/)
