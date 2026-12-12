"""Prepare or launch one budgeted Vertex job using an existing immutable build."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import urllib.parse

from .launch_optimization import TERMINAL
from .launch_pilot import PROJECT, PROJECT_NUMBER, GPU_ENV, api

REGION = "us-central1"
CAP = 50.
TIMEOUT_SECONDS = 3600
TRAINING_RESERVE_USD = 2.
OTHER_RESERVE_USD = 1.


def budget(review):
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(review["observed_at"])).total_seconds()
    if not 0 <= age <= 7200 or review["project"] != PROJECT:
        raise ValueError("Require a fresh cost review for the Stepwise project")
    prior = review["cumulative_gross_with_pending_usd"]
    cap = review["authorized_cap_usd"]
    if (not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in (prior, cap)) or prior < 0 or cap < CAP):
        raise ValueError("Invalid cumulative budget evidence")
    reserved = TRAINING_RESERVE_USD + OTHER_RESERVE_USD
    if prior + reserved > cap:
        raise ValueError(f"Cumulative cap has insufficient room: {prior:.2f} + {reserved:.2f} > {cap:.2f}")
    return {"maximum_planned_usd": prior + reserved, "authorized_cap_usd": cap}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--image", required=True, help="Immutable image from the completed cloud build")
    spend = p.add_mutually_exclusive_group(required=True)
    spend.add_argument("--budget-review", type=Path)
    spend.add_argument("--without-spend-cap", action="store_true",
                       help="Only when the operator has expressly authorized this uncapped run")
    p.add_argument("--submit", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"stepwise-ms3-matched-[a-z0-9-]{1,35}", args.name):
        raise ValueError("Use a unique matched run name")
    if not re.fullmatch(
            rf"{REGION}-docker\.pkg\.dev/{PROJECT}/stepwise/ms3-matched@sha256:[a-f0-9]{{64}}",
            args.image):
        raise ValueError("Use the immutable ms3-matched Artifact Registry image")
    envelope = ({"mode": "operator_authorized_no_spend_cap"} if args.without_spend_cap
                else budget(json.loads(args.budget_review.read_text())))
    payload = {"displayName": args.name, "labels": {"milestone": "ms3", "experiment": "matched"},
               "jobSpec": {"serviceAccount": f"stepwise-runtime@{PROJECT}.iam.gserviceaccount.com",
                           "scheduling": {"strategy": "SPOT", "timeout": f"{TIMEOUT_SECONDS}s",
                                          "restartJobOnWorkerRestart": False, "disableRetries": True},
                           "workerPoolSpecs": [{"replicaCount": "1",
                               "machineSpec": {"machineType": "n1-standard-8",
                                               "acceleratorType": "NVIDIA_TESLA_T4", "acceleratorCount": 1},
                               "containerSpec": {"imageUri": args.image,
                                   "args": ["--output-uri", f"gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.name}"],
                                   "env": [{"name": "WANDB_SECRET_RESOURCE", "value":
                                           f"projects/{PROJECT_NUMBER}/secrets/stepwise-ms3-wandb/versions/1"},
                                           *GPU_ENV]}}]}}
    if not args.submit:
        print(json.dumps({"budget": envelope, "request": payload}, indent=2))
        return
    for region in ("us-central1", "us-east1", "us-west1"):
        parent = f"https://{region}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{region}/customJobs"
        query = {"pageSize": 100}
        while True:
            page = api(parent + "?" + urllib.parse.urlencode(query))
            for job in page.get("customJobs", []):
                if job["displayName"] == args.name or job["state"] not in TERMINAL:
                    raise ValueError("A same-name or active job already exists")
            if not page.get("nextPageToken"):
                break
            query["pageToken"] = page["nextPageToken"]
    parent = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{REGION}/customJobs"
    job = api(parent, payload)
    print(json.dumps({"job": job["name"], "state": job["state"], "budget": envelope}))


if __name__ == "__main__":
    main()
