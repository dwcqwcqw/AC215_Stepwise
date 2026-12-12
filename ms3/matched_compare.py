"""Compare three trained scorers and the two archived Gemini arms on paired essays."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .data import CRITERIA
from .matched_data import MANIFESTS, blind_data, read, sha, write
from .modernbert_moe import metrics, targets

CANDIDATES = ("Qwen3.5 0.8B LoRA", "ModernBERT MoE 460", "ModernBERT MoE 4096")
GEMINI = ("Gemini + RAG", "Gemini no RAG")


def load_colab(path, ids, input_sha, expected_checkpoint):
    data = read(path)
    if (data["spec"] != {"input_sha256": input_sha, "checkpoint": expected_checkpoint}
            or data["ids"] != ids or len(data["scores"]) != len(ids)):
        raise ValueError(f"Archived prediction receipt does not match the cohort and checkpoint: {path}")
    return {row_id: dict(zip(CRITERIA, scores))
            for row_id, scores in zip(ids, data["scores"], strict=True)}


def matrix(predictions, ids):
    values = np.array([[predictions[row_id][c] for c in CRITERIA] for row_id in ids], dtype=float)
    if not np.isfinite(values).all() or not ((0 <= values) & (values <= 9)).all():
        raise ValueError("Predictions must contain four finite bands in [0, 9]")
    return values


def compare(paths, new_model, source_dir):
    lock = read(MANIFESTS / "blind-lock.json")
    inputs = blind_data(source_dir)
    ids = [row["id"] for row in inputs]
    input_sha = lock["inputs_sha256"]
    qwen, old_moe, new_moe, gemini = paths
    new_data = read(new_moe)
    gemini_data = read(gemini)
    if (new_data["inputs_sha256"] != input_sha or gemini_data["inputs_sha256"] != input_sha
            or gemini_data["model"] != "gemini-3.8-flash" or gemini_data["requested_per_arm"] != 72):
        raise ValueError("Evaluation inputs differ from the registered cohort")
    receipt = read(new_model / "receipt.json")
    if (receipt["status"] != "completed"
            or new_data["checkpoint_sha256"] != receipt["checkpoint_sha256"]
            or sha(new_model / "model.safetensors") != receipt["checkpoint_sha256"]
            or receipt["training_records_sha256"] != read(MANIFESTS / "train.json")["records_sha256"]
            or receipt["validation_records_sha256"] != read(MANIFESTS / "validation.json")["records_sha256"]):
        raise ValueError("New predictions must be tied to the registered trained checkpoint")
    qwen_hashes = ["87518329c980bdf9a98647d2a5f6330da0b8615cdd51714abfc929c42643fbab",
                   "d339ec00f9a52fc45e33b50c4dd43ad94ef33dde56d2e6bd06b2157277b91a06"]
    moe_hash = "c0a42e5165116c3b4c8fff45b5677c96c22710e595e6136036080d78998ae9c3"
    predictions = {CANDIDATES[0]: load_colab(qwen, ids, input_sha, qwen_hashes),
                   CANDIDATES[1]: load_colab(old_moe, ids, input_sha, moe_hash),
                   CANDIDATES[2]: new_data["predictions"]}
    if any(set(values) != set(ids) for values in predictions.values()):
        raise ValueError("Each trained scorer must return all 72 predictions")
    for arm in GEMINI:
        predictions[arm] = {row_id: item["prediction"]
                            for row_id, item in gemini_data["predictions"][arm].items()
                            if item.get("prediction") is not None}
        if len(predictions[arm]) != 71 or not set(predictions[arm]) <= set(ids):
            raise ValueError("Unexpected Gemini coverage")
    matched = [row_id for row_id in ids if all(row_id in values for values in predictions.values())]
    if len(matched) != 70:
        raise ValueError("The common evaluation cohort must contain 70 essays")

    rows = {row["id"]: row for row in blind_data(source_dir, include_references=True)}
    y = targets([rows[row_id] for row_id in matched])
    values = {name: matrix(predictions[name], matched) for name in predictions}
    results = {name: metrics(scores, y) for name, scores in values.items()}
    draws = np.random.default_rng(215).integers(0, len(matched), size=(20000, len(matched)))
    pairs = {}
    for a, b in combinations(results, 2):
        gain = np.abs(values[b] - y) - np.abs(values[a] - y)
        pairs[f"{a} vs {b}"] = {
            "macro_gain": float(gain.mean()),
            "macro_gain_95ci": np.quantile(gain.mean(1)[draws].mean(1), [.025, .975]).tolist(),
            "grammar_gain": float(gain[:, 3].mean()),
            "grammar_gain_95ci": np.quantile(gain[:, 3][draws].mean(1), [.025, .975]).tolist()}
    return {"status": "completed", "registered_essays": len(ids), "matched_essays": len(matched),
            "input_sha256": input_sha, "labels": lock["reference_scope"], "results": results,
            "complete": {name: len(p) for name, p in predictions.items()},
            "paired_bootstrap": pairs, "lowest_trained_scorer_mae": min(
                CANDIDATES, key=lambda name: results[name]["macro_mae"]),
            "new_checkpoint_sha256": receipt["checkpoint_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qwen", "original-moe", "new-moe", "gemini", "new-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = compare((args.qwen, args.original_moe, args.new_moe, args.gemini),
                     args.new_model, args.source_dir)
    if args.wandb:
        import wandb
        with wandb.init(entity="bel472-kkr", project="stepwise-ms3", group="ms3-matched-cloud",
                        name="matched-72-essay-comparison", job_type="evaluation",
                        settings=wandb.Settings(base_url="https://api.forge.coreweave.com", disable_git=True),
                        config={"registered_essays": 72, "matched_essays": 70,
                                "cohort_sha256": result["input_sha256"]}) as run:
            rows = [[name, result["complete"][name], row["macro_mae"], *row["criterion_mae"].values(),
                     *row["band_mae"].values()] for name, row in result["results"].items()]
            table = wandb.Table(columns=["model", "coverage", "MAE", *CRITERIA, "low", "mid", "high"], data=rows)
            run.log({"matched_comparison": table, "macro_mae": wandb.plot.bar(
                table, "model", "MAE", title="Four-criterion MAE on 70 paired essays")})
            run.summary["lowest_trained_scorer_mae"] = result["lowest_trained_scorer_mae"]
            result["wandb_url"] = run.url
    write(args.output, result)


if __name__ == "__main__":
    main()
