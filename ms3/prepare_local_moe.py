"""Install the evaluated MoE release into the local Compose model volume."""

import fcntl
from pathlib import Path
from shutil import copyfile, copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .matched_data import read, sha
from .matched_release import expected_weights, release_spec, validate, write_manifest

REPO = "Baileyy/stepwise-ielts-modernbert-moe"
REVISION = "a717d7902963f5f6a38a724e2decd629f7181b23"
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
RECEIPTS = Path("/app/docs/ms3/matched-cloud")


def download(name, destination):
    with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120) as response:
        with destination.open("wb") as output:
            copyfileobj(response, output, length=1024 * 1024)


def prepare(folder):
    """Publish a complete checked bundle only after all downloads succeed."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / f".{folder.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(folder)


def install(folder):
    try:
        validate(folder)
        if all((folder / "modernbert-tokenizer" / name).is_file() for name in TOKENIZER_FILES):
            print("Using cached ModernBERT MoE checkpoint.", flush=True)
            return
    except (OSError, ValueError, KeyError):
        pass
    print(f"Preparing ModernBERT MoE from {REPO} at {REVISION}.", flush=True)
    with TemporaryDirectory(dir=folder.parent) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        copyfile(RECEIPTS / "moe-4096-training-receipt.json", staging / "receipt.json")
        copyfile(RECEIPTS / "final-matched-comparison.json", staging / "quality-comparison.json")
        quality = read(staging / "quality-comparison.json")
        candidate, _ = release_spec(quality)
        weight = "model.safetensors"
        download(weight, staging / weight)
        if sha(staging / weight) != expected_weights(candidate, quality)[weight]:
            raise ValueError("Hugging Face checkpoint SHA-256 differs from the evaluated release.")
        tokenizer = staging / "modernbert-tokenizer"
        tokenizer.mkdir()
        for name in TOKENIZER_FILES:
            download(name, tokenizer / name)
        write_manifest(staging)
        folder.mkdir(exist_ok=True)
        (folder / "deployment-manifest.json").unlink(missing_ok=True)
        cached_tokenizer = folder / "modernbert-tokenizer"
        cached_tokenizer.mkdir(exist_ok=True)
        for name in TOKENIZER_FILES:
            (tokenizer / name).replace(cached_tokenizer / name)
        for name in (weight, "receipt.json", "quality-comparison.json", "deployment-manifest.json"):
            (staging / name).replace(folder / name)


if __name__ == "__main__":
    import os

    prepare(Path(os.environ["MS3_MODEL_DIR"]))
