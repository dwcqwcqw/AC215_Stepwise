# Backend coverage gaps

The host Python suite includes every module in services and shared. Separate Docker, browser and live model checks do not contribute to these counts.

| Module | Covered lines | Functions with missed statements |
| --- | ---: | --- |
| `services/api/main.py` | 114/129 | `ModelEssayRequest.source_or_position`, `ready`, `retrieve_context`, `research_scoring`, `generate_request`, `feedback`, `model_essay`, `module scope` |
| `services/chunk/main.py` | 16/24 | `build_chunks`, `main` |
| `services/index/main.py` | 0/35 | `main`, `module scope` |
| `services/ingest/main.py` | 0/104 | `collect`, `clean`, `record`, `descriptor_statements`, `rubric_cells`, `key_criteria`, `main`, `module scope` |
| `services/web/main.py` | 40/43 | `proxy` |
| `shared/assessment.py` | 206/213 | `repair_reason`, `assess.assess_criterion`, `assess_model_essay`, `complete_model_feedback` |
| `shared/band_matching.py` | 63/66 | `score_summary`, `review_bands` |
| `shared/calibration.py` | 28/29 | `load` |
| `shared/common.py` | 15/22 | `write_json`, `jsonl`, `log` |
| `shared/continuation.py` | 25/26 | `Continuations.run` |
| `shared/gemini.py` | 129/144 | `access_token`, `stream_response.consume`, `generate` |
| `shared/model_assessment.py` | 145/154 | `ordered_records`, `materialize_feedback`, `complete_model_feedback`, `complete_model_feedback.criterion` |
| `shared/model_commentary.py` | 88/89 | `comment_on_essay` |
| `shared/qwen_flow.py` | 177/184 | `validate_qwen_result`, `materialize_feedback`, `explain_scores`, `generate_essay` |
| `shared/research_scorer.py` | 70/142 | `ResearchWorker.request`, `worker`, `load_model`, `numeric_artifact_status`, `load_numeric_model`, `numeric_score`, `load_moe_model`, `moe_score`, `score` |
| `shared/retrieval.py` | 25/44 | `embedder`, `database`, `retrieve`, `assessment_context` |
| `shared/targeting.py` | 45/49 | `calibration_feedback`, `apply_focus_edits` |
