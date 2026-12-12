"""Score the locked blind cohort in Vertex from a completed training artifact."""
import argparse
import json
from pathlib import Path
import tempfile

from .matched_data import read, sha
from .modernbert_moe import predict_blind

PREFIX = "gs://stepwise-ms3-output-238092527041/stepwise-ms3-matched-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-uri", required=True)
    args = parser.parse_args()
    uri = args.artifact_uri.rstrip("/")
    if not uri.startswith(PREFIX) or "/attempt-" not in uri:
        raise ValueError("Expected a completed matched training attempt")
    from google.cloud import storage
    import torch
    torch.set_num_threads(4)
    bucket, prefix = uri.removeprefix("gs://").split("/", 1)
    bucket = storage.Client().bucket(bucket)
    output = bucket.blob(prefix + "/blind-predictions.json")
    with tempfile.TemporaryDirectory(prefix="stepwise-blind-") as folder:
        folder = Path(folder)
        for name in ("receipt.json", "model.safetensors"):
            bucket.blob(f"{prefix}/{name}").download_to_filename(str(folder / name), timeout=180)
        predictions = folder / "blind-predictions.json"
        predict_blind(None, folder, predictions, "cpu")
        output.metadata = {"sha256": sha(predictions)}
        output.upload_from_filename(str(predictions), if_generation_match=0, timeout=60)
        print(json.dumps({"status": "completed", "predictions": output.name,
                          "count": len(read(predictions)["predictions"]),
                          "sha256": sha(predictions)}), flush=True)


if __name__ == "__main__":
    main()
