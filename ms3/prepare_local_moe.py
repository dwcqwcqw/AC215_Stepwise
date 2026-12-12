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
TOKENIZER_SHA256 = {
    "config.json": "1609d59e627c33eaed524b4f01e546d42e84190a079a5a5ded84b212c41c324f",
    "tokenizer.json": "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
    "tokenizer_config.json": "3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2",
    "special_tokens_map.json": "ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
}
RECEIPTS = Path("/app/docs/ms3/matched-cloud")


def download(name, destination):
    with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=120) as response:
        with destination.open("wb") as output:
            copyfileobj(response, output, length=1024 * 1024)


def tokenizer_verified(folder):
    return all(sha(folder / name) == expected for name, expected in TOKENIZER_SHA256.items())


def prepare(folder):
    """Publish a complete checked bundle only after all downloads succeed."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / f".{folder.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(folder)


def install(folder):
    try:
        validate(folder)
        if tokenizer_verified(folder / "modernbert-tokenizer"):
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
        for name in TOKENIZER_SHA256:
            download(name, tokenizer / name)
        if not tokenizer_verified(tokenizer):
            raise ValueError("Hugging Face tokenizer files differ from the pinned source.")
        write_manifest(staging)
        folder.mkdir(exist_ok=True)
        (folder / "deployment-manifest.json").unlink(missing_ok=True)
        cached_tokenizer = folder / "modernbert-tokenizer"
        cached_tokenizer.mkdir(exist_ok=True)
        for name in TOKENIZER_SHA256:
            (tokenizer / name).replace(cached_tokenizer / name)
        for name in (weight, "receipt.json", "quality-comparison.json", "deployment-manifest.json"):
            (staging / name).replace(folder / name)


if __name__ == "__main__":
    import os

    prepare(Path(os.environ["MS3_MODEL_DIR"]))
