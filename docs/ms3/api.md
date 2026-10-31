# MS3 trained research scorer API

Implementation is on `milestone3`. **Live deployment verification is still pending.**

## Request

`POST /api/research-score`, `Content-Type: application/json`.

Fields: `prompt` is the Task 2 question (10–2,000 characters); `essay` is typed or pasted
text (1–15,000 characters). Both require nonblank content. The prototype model has an
additional 1,536-token combined prompt/output context limit; oversized requests do not
silently truncate the learner's writing.

After deployment, reproduce the demonstration using the original MS3 example:

```bash
curl --fail-with-body --show-error \
  https://stepwise-one.vercel.app/api/research-score \
  -H 'Content-Type: application/json' \
  --data-binary @data/ms3/demo-request.json
```

## Response contract

- `mode`: `trained_research_scorer`.
- `scores`: exactly `TR`, `CC`, `LR`, `GRA`; numeric values between 0 and 9.
- `model` and `model_revision`: immutable base model identity.
- `training_run_id`: the actual completed W&B training run.
- `data_sha256`: exact source dataset fingerprint.
- `latency_ms`: model generation/output-parsing duration; excludes worker/model initialization and gateway transport. Backend completion logs record the full backend request duration.
- `notice`: research/third-party-label limitation.
- Response header `X-Request-ID`: correlates the request with backend logs.

No example scores are presented here before a real deployed inference succeeds.
Missing training artifacts, missing completed receipts or invalid model outputs return 503.
Malformed, blank or over-context inputs return 422 with an explanation. Existing `/api/feedback` continues
to provide the established official-rubric Gemini feedback flow.

## Monitoring

Each HTTP response emits an `http_request_completed` structured log with route template,
request ID, method, status, completion and elapsed time. Streaming requests record total
stream duration. Logs exclude request bodies, query strings, authorization headers and essays.
HTTP status alone does not detect every semantic error inside a streaming response.

After deployment, inspect the request logs in the existing project:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="stepwise-api" AND jsonPayload.event="http_request_completed"' \
  --project=stepwise-ac215-20261010 --location=us-east4 \
  --bucket=_Default --view=_AllLogs --limit=20 --format=json
```

The local HTTP-contract tests use an injected predictor to verify response handling.
They are separate from the required real cloud training and deployed inference evidence.

The project stores its log buckets in `us-east4`. A project-only log query can return
"Permission denied for all log views" despite the caller having the necessary permissions;
select the actual regional bucket and view explicitly. `python -m ms3.monitor --pipeline RUN_ID`
uses this view and the platform's `ml_job` resource type for training logs.

The Cloud Run serving image keeps the established API/RAG environment separate from the
Transformers 5 model environment because their Hugging Face Hub version requirements conflict.
A persistent model process receives one request at a time through private stdin/stdout pipes;
it opens no additional network port. Worker failure or a 280-second response deadline returns
503, and the next request starts a fresh worker. Raw learner text is not logged.


Formal quality measurements use A100 FP16 generation; the server uses CPU FP32.
Deployment checks verify response structure, model provenance and real inference.
They do not by themselves establish full numerical equivalence across hardware.
