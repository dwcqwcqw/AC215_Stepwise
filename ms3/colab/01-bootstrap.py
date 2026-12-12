# @title Configure the repository checkout and frozen input manifests
import os
from pathlib import Path

REPO = Path(os.environ.get("STEPWISE_REPO", Path.cwd())).resolve()
INPUTS = REPO / "ms3/colab/inputs"
ROOT = Path(os.environ.get("STEPWISE_WORK", "/content/stepwise-ms3-diversity"))
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
if not (INPUTS / "registry.json").is_file():
    raise FileNotFoundError("Run from the Stepwise repository checkout.")
