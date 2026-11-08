# Milestone 3: training and product integration

The [main MS3 README](../README.md) is the submission guide. It explains the dataset and splits, Qwen and ModernBERT MoE training, W&B training figures, matched evaluation, the four-step interface, API, deployment, monitoring, and tests. Its results use Writing9 site labels as references, not verified IELTS examiner scores.

## Reproduce the matched MoE experiment

Follow the [matched experiment guide](../docs/ms3/matched-cloud/README.md) to reconstruct the pinned dataset, run ModernBERT training on Vertex AI, select a checkpoint on validation data, and reproduce the matched evaluation. The [operations runbook](../docs/ms3/matched-cloud/operations.md) covers training, deployment and request examples. [MoE training run in W&B](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/z6r59g8o) · [Qwen adapter training run](https://forge.coreweave.com/wandb/bel472-kkr/stepwise-ms3/runs/fej4n179).

## Automated Qwen pipeline

The completed `stepwise-ms3-formal-20261031-f-subset` Vertex Pipeline runs data preparation, Qwen training, before/after evaluation and artifact upload inside a Custom Training task. This earlier pipeline satisfies the automated workflow requirement; the later matched MoE training and evaluation ran as Vertex Custom Jobs. It used a different dataset and test cohort from the matched comparison in the main README. [Pipeline source](pipeline.py) · [Pipeline configuration](pipeline.json) · [Successful pipeline evidence](../docs/ms3/evidence/formal-pipeline-succeeded-detail.jpg).

```sh
MS3_TRAIN_IMAGE=us-central1-docker.pkg.dev/stepwise-ac215-20261010/stepwise/ms3-training@sha256:5faef7e28cf12f6040d5cc5568b687e0fc96a0c01ec755effe286d0b1794f40d
python3 -m ms3.launch_pipeline \
  --run stepwise-ms3-reproduce-1 --image "$MS3_TRAIN_IMAGE" \
  --config ms3/config-subset.json --batch-size 4 --strategy SPOT --region us-central1 \
  --machine-type a2-highgpu-1g --accelerator-type NVIDIA_TESLA_A100 --hours 1.5 --max-pending-seconds 1800
python3 -m ms3.monitor --pipeline stepwise-ms3-reproduce-1 --region us-central1
```

Run from the repository root using an authorized Cloud Shell session, existing training service account and W&B Secret Manager configuration. The W&B key is read at runtime and must not be committed. [Earlier pipeline execution and limitations](../docs/ms3/report.md).

## Production, monitoring and tests

[Current product flow and API](../README.md#4-product-experience-from-draft-to-checked-reference-essay) · [Cloud Logging and metrics](../README.md#production-monitoring) · [Deployment and API examples](../docs/ms3/matched-cloud/operations.md) · [Local and integration tests](../README.md#verification). The historical Qwen research API is described separately in [the earlier API record](../docs/ms3/api.md).
