# Stepwise MS4 team presentation

[Download the presentation PDF](Stepwise_MS4_Presentation.pdf) · [HTML slide source](slides.html)

Give the presentation as a four-person team. Open the PDF in full screen or open the local HTML slides and advance with the arrow keys. The TF presentation runs 15 minutes followed by questions.

| Time | Slides | Speaker focus |
| --- | --- | --- |
| 0:00–3:00 | 1–2 | Define the learner problem and show the draft, feedback, goals and reference flow. Explain what an estimated band means. |
| 3:00–7:00 | 3–4 | Show how Compose starts the index, API and web. Trace the question and essay to the local worker, then explain where Qdrant and Gemini are used and how target-blind verification works. |
| 7:00–10:00 | 5 | Open the CI workflow. Explain which boundaries the deterministic tests replace, what the real Docker smoke exercises, and where to find artifacts and coverage. |
| 10:00–15:00 | 6–7 | Demo the sample and range selection. Compare selected range with the independent score, show the download, and connect the image and health checks to the MS5 deployment plan. |

Before the meeting, start the team’s prepared local stack and run `make verify` with authorized Vertex credentials. Use the sample draft for the live demo. The [saved browser walkthrough](evidence/README.md) can illustrate the UI if Gemini is unavailable. The local scoring path can still show real inference without Google credentials.

Every member should be ready to open [Compose](../../compose.yaml), [the API routes](../../services/api/main.py), [the generation flow](../../shared/qwen_flow.py), [the model bootstrap](../../ms3/prepare_local_moe.py) and [CI](../../.github/workflows/ms4-ci.yml). For submission, the course requests the full SHA of the team’s final `milestone4` commit on Canvas. [Official presentation and submission instructions](https://harvard-iacs.github.io/2026-AC215/milestone4/)
