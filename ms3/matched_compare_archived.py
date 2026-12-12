"""Compare Vertex predictions with archived Writing9 results if the old MoE cache is unavailable."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from ms3.matched_compare import CANDIDATES, GEMINI, load_colab, matrix
from ms3.matched_data import MANIFESTS, blind_data, read, write
from ms3.matched_release import QWEN
from ms3.modernbert_moe import metrics, targets

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--predictions", type=Path, required=True)
p.add_argument("--training-receipt", type=Path, required=True)
p.add_argument("--qwen", type=Path, required=True)
p.add_argument("--gemini", type=Path, required=True)
p.add_argument("--history", type=Path, required=True)
p.add_argument("--source-dir", type=Path)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
lock = read(MANIFESTS / "blind-lock.json")
input_sha = lock["inputs_sha256"]
new = read(args.predictions)
training = read(args.training_receipt)
history = read(args.history)
gemini = read(args.gemini)
if not (new["inputs_sha256"] == history["input_sha256"] == gemini["inputs_sha256"] == input_sha):
    raise ValueError("Inputs differ from the locked cohort")
if not (training["status"] == "completed" and training["target_blind"]
        and training["actual_encoder_finetune_selected"]
        and training["training_records_sha256"] == read(MANIFESTS / "train.json")["records_sha256"]
        and training["validation_records_sha256"] == read(MANIFESTS / "validation.json")["records_sha256"]
        and new["checkpoint_sha256"] == training["checkpoint_sha256"]):
    raise ValueError("Training receipt and scored checkpoint do not match")
if history["matched"] != 70 or gemini["model"] != "gemini-3.8-flash":
    raise ValueError("Unexpected historical scope")
rows = blind_data(args.source_dir, include_references=True)
ids = [row["id"] for row in rows]
qwen_digests = [QWEN["adapter/adapter_model.safetensors"], QWEN["head.safetensors"]]
predictions = {CANDIDATES[0]: load_colab(args.qwen, ids, input_sha, qwen_digests),
               CANDIDATES[2]: new["predictions"]}
if any(set(values) != set(ids) for values in predictions.values()):
    raise ValueError("Each trained model must complete all 72 essays")
for name in GEMINI:
    predictions[name] = {row_id: item["prediction"] for row_id, item in gemini["predictions"][name].items()
                         if item.get("prediction") is not None}
    if len(predictions[name]) != 71 or not set(predictions[name]) <= set(ids):
        raise ValueError("Unexpected Gemini coverage")
matched = [row for row in rows if all(row["id"] in values for values in predictions.values())]
if len(matched) != 70:
    raise ValueError("Expected 70 paired essays")
matched_ids = [row["id"] for row in matched]
reference = targets(matched)
arrays = {name: matrix(values, matched_ids) for name, values in predictions.items()}
result = {name: metrics(values, reference) for name, values in arrays.items()}
for name, archived_name in ((CANDIDATES[0], "Qwen LoRA"), *((g, g) for g in GEMINI)):
    known = history["results"][archived_name]
    trial = result[name]
    flat = {"macro_mae": trial["macro_mae"], **trial["criterion_mae"], **trial["band_mae"]}
    if any(abs(value - known[key]) > .000501 for key, value in flat.items()):
        raise ValueError(f"Reproduced aggregates disagree with recorded results: {name}")
archived_moe = history["results"]["ModernBERT MoE"]
result[CANDIDATES[1]] = {"macro_mae": archived_moe["macro_mae"],
                         "criterion_mae": {c: archived_moe[c] for c in ("TR","CC","LR","GRA")},
                         "band_mae": {band: archived_moe[band] for band in ("low","mid","high")},
                         "band_n": result[CANDIDATES[2]]["band_n"]}
draws = np.random.default_rng(215).integers(0, len(matched), size=(20000, len(matched)))
pairs = {}
for a, b in combinations(arrays, 2):
    gain = np.abs(arrays[b] - reference) - np.abs(arrays[a] - reference)
    pairs[f"{a} vs {b}"] = {
        "macro_gain": float(gain.mean()),
        "macro_gain_95ci": np.quantile(gain.mean(1)[draws].mean(1), [.025, .975]).tolist(),
        "grammar_gain": float(gain[:, 3].mean()),
        "grammar_gain_95ci": np.quantile(gain[:, 3][draws].mean(1), [.025, .975]).tolist()}
receipt = {"status": "completed", "registered_essays": len(rows), "matched_essays": len(matched),
           "input_sha256": input_sha, "labels": lock["reference_scope"],
           "results": {name: result[name] for name in (*CANDIDATES, *GEMINI)},
           "complete": {**{name: len(values) for name, values in predictions.items()}, CANDIDATES[1]: 72},
           "paired_bootstrap": pairs,
           "lowest_trained_scorer_mae": min(CANDIDATES, key=lambda name: result[name]["macro_mae"]),
           "new_checkpoint_sha256": new["checkpoint_sha256"],
           "evidence": {CANDIDATES[0]: "CPU replay of the pinned Qwen checkpoint with matching historical aggregates",
                        CANDIDATES[1]: "Historical aggregate on the same 70 essays. No new paired intervals for this arm.",
                        CANDIDATES[2]: "Vertex blind predictions tied to the completed training checkpoint"}}
write(args.output, receipt)
