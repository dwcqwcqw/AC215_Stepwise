"""Run one frozen-cohort ModernBERT experiment in Vertex, with immutable outputs."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from .matched_data import MANIFESTS, read, sha
from .modernbert_moe import BASE_SHA, HEAD_EPOCHS, JOINT_EPOCHS, MODEL, REVISION, SEED, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-uri", required=True)
    args = parser.parse_args()
    root = "gs://stepwise-ms3-output-238092527041/stepwise-ms3-matched-"
    if not args.output_uri.startswith(root):
        raise ValueError("Use the existing MS3 bucket and a new matched run prefix")
    from google.cloud import secretmanager, storage
    import wandb
    name = args.output_uri.rstrip("/").rsplit("/", 1)[-1]
    bucket_name, prefix = args.output_uri.removeprefix("gs://").rstrip("/").split("/", 1)
    prefix += "/attempt-" + uuid4().hex
    bucket = storage.Client().bucket(bucket_name)
    secret_name = os.environ["WANDB_SECRET_RESOURCE"]
    secret = secretmanager.SecretManagerServiceClient().access_secret_version(name=secret_name)
    os.environ["WANDB_API_KEY"] = secret.payload.data.decode().strip()
    with tempfile.TemporaryDirectory(prefix="stepwise-moe-") as path:
        run = wandb.init(project="stepwise-ms3", entity="bel472-kkr", name=name,
                         group="ms3-matched-cloud", dir=path,
                         settings=wandb.Settings(base_url="https://api.forge.coreweave.com", disable_git=True),
                         config={"model": MODEL, "revision": REVISION, "base_sha256": BASE_SHA,
                                 "seed": SEED, "head_epochs": HEAD_EPOCHS, "joint_epochs": JOINT_EPOCHS,
                                 "training_records": 4096, "validation_records": 256,
                                 "train_sha256": read(MANIFESTS / "train.json")["records_sha256"],
                                 "dev_sha256": read(MANIFESTS / "validation.json")["records_sha256"]})
        output = Path(path)
        try:
            receipt = train(None, output, run)
            for filename in ("history.json", "model.safetensors", "receipt.json"):
                item = output / filename
                blob = bucket.blob(f"{prefix}/{filename}")
                blob.metadata = {"sha256": sha(item)}
                blob.upload_from_filename(str(item), if_generation_match=0, timeout=180)
            run.summary.update({"validation_macro_mae": receipt["joint_selected"]["macro_mae"],
                                "selected_joint_epoch": receipt["joint_selected"]["epoch"],
                                "artifact_uri": f"gs://{bucket_name}/{prefix}",
                                "checkpoint_sha256": receipt["checkpoint_sha256"]})
        except BaseException:
            history = output / "history.json"
            try:
                if history.is_file():
                    bucket.blob(f"{prefix}/partial-history.json").upload_from_filename(
                        str(history), if_generation_match=0, timeout=60)
            finally:
                run.finish(exit_code=1)
            raise
        run.finish()
        print(json.dumps({"status": "completed", "artifact_uri": f"gs://{bucket_name}/{prefix}",
                          "wandb_run_id": run.id}), flush=True)


if __name__ == "__main__":
    main()
