# MS4 browser walkthrough

These screenshots come from Chromium on the local Stepwise web gateway and API. The test supplies deterministic responses for the model and rubric boundaries so the feedback and reference essay are reproducible. The result values shown here are from that test.

[Draft](draft.jpg) · [Feedback](feedback.jpg) · [Goals](goals.jpg) · [Checked reference essay](model.jpg)

Run `STEPWISE_EVIDENCE_DIR=runtime/browser-evidence make test-system` to reproduce the screenshots. The final download and the retry case also run in that suite. [Test guide](../testing.md)
