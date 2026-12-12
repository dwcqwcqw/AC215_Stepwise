"""Bind a serving bundle to the paired comparison and selected checkpoint."""
from functools import lru_cache
from pathlib import Path

from .matched_data import MANIFESTS, read, sha, write

BUNDLES = {
    "Qwen3.5 0.8B LoRA": ("qwen-numeric-v1", ("adapter/adapter_config.json",
                           "adapter/adapter_model.safetensors", "head.safetensors")),
    "ModernBERT MoE 460": ("modernbert-moe-v1", ("model.safetensors",)),
    "ModernBERT MoE 4096": ("modernbert-moe-v1", ("model.safetensors",)),
}
QWEN = {"adapter/adapter_config.json": "f01818c8851e7bd2c6984ed0ffd473ce8655f9e8c1e17f14c5b60e24804f4b23",
        "adapter/adapter_model.safetensors": "87518329c980bdf9a98647d2a5f6330da0b8615cdd51714abfc929c42643fbab",
        "head.safetensors": "d339ec00f9a52fc45e33b50c4dd43ad94ef33dde56d2e6bd06b2157277b91a06"}
OLD_MOE = "c0a42e5165116c3b4c8fff45b5677c96c22710e595e6136036080d78998ae9c3"


def release_spec(quality):
    baselines = ("Gemini + RAG", "Gemini no RAG")
    if (quality.get("status") != "completed" or quality["matched_essays"] != 70
            or quality["registered_essays"] != 72
            or quality["input_sha256"] != read(MANIFESTS / "blind-lock.json")["inputs_sha256"]
            or set(quality["results"]) != set(BUNDLES) | set(baselines)):
        raise ValueError("Require the completed matched Writing9 evaluation")
    candidate = min(BUNDLES, key=lambda name: quality["results"][name]["macro_mae"])
    if candidate != quality["lowest_trained_scorer_mae"] or quality["complete"][candidate] != 72:
        raise ValueError("Release candidate does not match the comparison")
    if not all(quality["paired_bootstrap"][f"{candidate} vs {name}"]["macro_gain_95ci"][0] > 0
               for name in baselines):
        raise ValueError("The selected scorer has not cleared both paired Gemini comparisons")
    return candidate, BUNDLES[candidate]


def expected_weights(candidate, quality):
    if candidate == "Qwen3.5 0.8B LoRA":
        return QWEN
    return {"model.safetensors": OLD_MOE if candidate == "ModernBERT MoE 460"
            else quality["new_checkpoint_sha256"]}


def write_manifest(folder):
    quality = read(folder / "quality-comparison.json")
    candidate, (scorer_format, weights) = release_spec(quality)
    manifest = {"protocol": "matched-writing9-72-v1", "candidate": candidate, "scorer_format": scorer_format,
                "files_sha256": {name: sha(folder / name) for name in
                                 ("quality-comparison.json", "receipt.json", *weights)}}
    check_manifest(folder, manifest, quality)
    write(folder / "deployment-manifest.json", manifest)
    return manifest


def check_manifest(folder, manifest, quality):
    candidate, (scorer_format, weights) = release_spec(quality)
    if (manifest["protocol"] != "matched-writing9-72-v1" or manifest["candidate"] != candidate
            or manifest["scorer_format"] != scorer_format
            or set(manifest["files_sha256"]) != {"quality-comparison.json", "receipt.json", *weights}):
        raise ValueError("Incomplete matched release manifest")
    for name, expected in manifest["files_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Release artifact changed: {name}")
    if any(manifest["files_sha256"][name] != expected
           for name, expected in expected_weights(candidate, quality).items()):
        raise ValueError("Release weights differ from the evaluated checkpoint")
    receipt = read(folder / "receipt.json")
    expected_model, expected_revision = (
        ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")
        if scorer_format == "qwen-numeric-v1" else
        ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"))
    if (receipt.get("status") != "completed" or receipt.get("target_blind") is not True
            or receipt.get("actual_encoder_finetune_selected") is not True
            or receipt.get("scorer_format") != scorer_format
            or receipt.get("model") != expected_model or receipt.get("revision") != expected_revision):
        raise ValueError("Serving receipt does not certify the selected scorer")


@lru_cache(maxsize=4)
def validate(folder):
    folder = Path(folder)
    manifest = read(folder / "deployment-manifest.json")
    check_manifest(folder, manifest, read(folder / "quality-comparison.json"))
    return manifest


def main():
    import argparse
    from shutil import copyfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--scorer-format")
    args = parser.parse_args()
    if args.verify:
        manifest = validate(args.folder)
        if args.scorer_format != manifest["scorer_format"]:
            raise ValueError("Image configuration and manifest do not match")
        if manifest["scorer_format"] == "modernbert-moe-v1":
            from .modernbert_moe import load_base
            load_base("cpu", args.folder / "model.safetensors", args.folder / "modernbert-tokenizer")
        return
    candidate, (scorer_format, _) = release_spec(read(args.folder / "quality-comparison.json"))
    if scorer_format == "modernbert-moe-v1":
        from huggingface_hub import hf_hub_download
        from .modernbert_moe import MODEL, REVISION
        destination = args.folder / "modernbert-tokenizer"
        destination.mkdir(exist_ok=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            copyfile(hf_hub_download(MODEL, name, revision=REVISION, token=False), destination / name)
    write_manifest(args.folder)
    print(candidate, scorer_format)


if __name__ == "__main__":
    main()
