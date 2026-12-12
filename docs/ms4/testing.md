# Stepwise MS4 testing

| Level | Tools and boundary | Cases |
| --- | --- | --- |
| Unit | pytest and Node's test runner | Contracts, the readable-English check, rounding, target blindness, evidence and citation validation, revision limits, Vertex transport, event parsing and failure recovery |
| Integration | FastAPI TestClient and deterministic model/index responses | Real API and web gateway contracts, gateway outages, terminal result/error handling, unreadable input rejected before scoring, fixed scores, 20 official-check fields, range selection and independent final rescore |
| System | Chromium with Playwright, the real web gateway and API | Sample draft, streamed feedback, four criteria, goals, final checked essay, download, and a provider error that preserves the draft |
| Container smoke | Docker Compose and Python smoke client | Build production images, ingest and index both official sources, validate the pinned checkpoint, score a real sample through the local gateway and verify real results in Chromium without Google authorization |
| Live provider smoke | Optional Vertex credentials | Live feedback provenance, Gemini reference generation, consistent final target-blind scores and checked quotes/citations |

The deterministic tests replace external provider inference and index reads. They retain the browser, HTTP stream and application logic. The container check exercises the stored checkpoint and Qdrant. The live check calls Vertex AI and records model versions.

## Run the checks

Install Python 3.12, [uv](https://docs.astral.sh/uv/), Node 22, npm and Playwright's Chromium.

```bash
npm ci
npx playwright install chromium
make lint
npm run build
make test
make coverage
make test-system
make run
make verify-score
make test-system-local
```

On Windows without `make`, start and stop the stack with `.\scripts\run.cmd` and `.\scripts\stop.cmd`, and run `python -m scripts.verify --score-only` for the score check.

`make lint` applies the full Pyflakes rules (`ruff check --select E9,F`) to `services`, `shared`, `scripts` and `tests`, and the narrower syntax and undefined-name rules to `ms3`.

`make coverage` includes the API, web gateway and shared backend modules. It fails below 50% and saves Cobertura XML in `runtime/coverage.xml`. Playwright writes failure traces and screenshots to `test-results/`. Use `STEPWISE_EVIDENCE_DIR=runtime/browser-evidence make test-system` to capture the passing workflow. In Linux CI, install Chromium system requirements via `npx playwright install --with-deps chromium`.

For the real full product smoke, first follow [Vertex setup](../setup.md#enable-written-feedback-and-reference-essays), then run `make verify`. The score-only receipt is `runtime/artifacts/score-verification.json`. The live receipt is `runtime/artifacts/verification.json`. Both include request IDs so the underlying calls can be matched to API logs. The November 21, 2026 local run passed with Gemini 3.8 Flash for draft feedback, reference generation, and feedback on the reference essay. A separate MoE request reproduced all four final scores. [Live Vertex verification receipt](evidence/live-vertex-verification.json)

## GitHub Actions

[MS4 CI](../../.github/workflows/ms4-ci.yml) runs on pushes and on pull requests targeting `milestone4`. The test job checks lint and build, collects backend coverage and runs browser cases. The Compose job builds the deployable images and tests the real scorer without Google credentials. Actions attaches the coverage, browser output, container logs and score receipt to each run. Live Gemini verification is run manually by a teammate with Vertex access.

Source: [AC215 Milestone 4](https://harvard-iacs.github.io/2026-AC215/milestone4/).
