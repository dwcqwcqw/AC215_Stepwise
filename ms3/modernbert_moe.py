"""Train the registered ModernBERT MoE and score the blind cohort after freezing."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .data import CRITERIA
from .local_baseline import rounded
from .matched_data import MANIFESTS, blind_data, read, sha, training_data, write
from .validation import records_digest

MODEL = "answerdotai/ModernBERT-base"
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
BASE_SHA = "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"
FORMAT = "modernbert-moe-v1"
SEED = 318
MAX_TOKENS = 1024
HEAD_EPOCHS = 12
JOINT_EPOCHS = 3


class TargetedMoEHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Dropout(.1),
                          nn.Linear(256, 256), nn.GELU()) for _ in range(4))
        self.gates = nn.ModuleList(nn.Linear(width, 4) for _ in range(4))
        self.outputs = nn.ModuleList(nn.Linear(256, 1) for _ in range(4))

    def forward(self, representation):
        features = torch.stack([expert(representation) for expert in self.experts], dim=1)
        weights = torch.stack([gate(representation).softmax(-1) for gate in self.gates], dim=1)
        mixed = torch.einsum("bte,bed->btd", weights, features)
        return torch.cat([output(mixed[:, i]) for i, output in enumerate(self.outputs)], dim=-1) + 4.5


def load_base(device, checkpoint=None, tokenizer_dir=None):
    from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel
    from huggingface_hub import hf_hub_download
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    if checkpoint is None:
        names += ("model.safetensors",)
    files = ({name: tokenizer_dir / name for name in names} if tokenizer_dir else
             {name: Path(hf_hub_download(MODEL, name, revision=REVISION, token=False)) for name in names})
    folder = files["config.json"].parent
    config = ModernBertConfig.from_json_file(str(files["config.json"]))
    config.reference_compile = False
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    head = TargetedMoEHead(config.hidden_size)
    if checkpoint is None:
        if sha(files["model.safetensors"]) != BASE_SHA:
            raise ValueError("ModernBERT base weights changed")
        encoder = ModernBertModel.from_pretrained(folder, config=config, attn_implementation="eager",
                                                  local_files_only=True)
    else:
        encoder = ModernBertModel(config)
        state = load_file(str(checkpoint))
        for prefix, model in (("encoder.", encoder), ("head.", head)):
            model.load_state_dict({k.removeprefix(prefix): v for k, v in state.items()
                                   if k.startswith(prefix)}, strict=True)
    return encoder.to(device).eval(), head.to(device).eval(), tokenizer


def encode(tokenizer, rows):
    tokens = tokenizer([r["prompt"] for r in rows], [r["essay"] for r in rows], truncation=False)
    masks = [[int(segment == 1) for segment in tokens.sequence_ids(i)] for i in range(len(rows))]
    if max(map(len, tokens["input_ids"])) > MAX_TOKENS or not all(map(any, masks)):
        raise ValueError("ModernBERT input exceeds registered context or has no essay tokens")
    return list(zip(tokens["input_ids"], masks))


def batch(tokenizer, tokens, indices, device):
    items = [tokens[i] for i in indices]
    encoded = tokenizer.pad([{"input_ids": ids, "attention_mask": [1] * len(ids)}
                             for ids, _ in items], padding=True, pad_to_multiple_of=8, return_tensors="pt")
    width = encoded["input_ids"].shape[1]
    mask = torch.tensor([m + [0] * (width - len(m)) for _, m in items], device=device)
    return encoded.to(device), mask


def pool(encoder, inputs, mask):
    hidden = encoder(**inputs).last_hidden_state.float()
    return (hidden * mask[..., None]).sum(1) / mask.sum(1)[:, None]


@torch.no_grad()
def features(encoder, tokenizer, tokens, device):
    encoder.eval()
    return torch.cat([pool(encoder, *batch(tokenizer, tokens, range(start, min(start + 8, len(tokens))), device))
                      for start in range(0, len(tokens), 8)])


def targets(rows):
    return np.array([[row["labels"][c] for c in CRITERIA] for row in rows], dtype=np.float32)


def metrics(prediction, reference):
    errors = np.abs(rounded(np.asarray(prediction)) - reference)
    masks = {"low": reference < 6, "mid": (reference >= 6) & (reference < 7.5),
             "high": reference >= 7.5}
    return {"macro_mae": float(errors.mean()),
            "criterion_mae": {c: float(errors[:, i].mean()) for i, c in enumerate(CRITERIA)},
            "band_mae": {k: float(errors[v].mean()) if v.any() else None for k, v in masks.items()},
            "band_n": {k: int(v.sum()) for k, v in masks.items()}}


def validation(head, x, y):
    head.eval()
    with torch.no_grad():
        result = metrics(head(x).cpu().numpy(), y)
    result["objective"] = float(np.mean([result["macro_mae"], result["criterion_mae"]["GRA"],
                                         result["band_mae"]["low"], result["band_mae"]["mid"]]))
    return result


def train(source, output, run):
    if not torch.cuda.is_available():
        raise RuntimeError("The registered training requires a Google Cloud GPU")
    training, development = training_data(source)
    torch.manual_seed(SEED)
    device = "cuda"
    encoder, head, tokenizer = load_base(device)
    encoder.requires_grad_(False)
    tokens, dev_tokens = encode(tokenizer, training), encode(tokenizer, development)
    x = features(encoder, tokenizer, tokens, device)
    dev_x = features(encoder, tokenizer, dev_tokens, device)
    y = torch.as_tensor(targets(training), device=device)
    dev_y = targets(development)
    weights = torch.as_tensor([1., 1., 1., 1.5], device=device) * (1 + .25 * (y < 7.5))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    rng = np.random.default_rng(SEED)
    history, best_head, head_state = [], None, None

    def log(stage, epoch, value):
        item = {"stage": stage, "epoch": epoch, **value}
        history.append(item)
        write(output / "history.json", history)
        print(json.dumps(item), flush=True)
        if run:
            run.log({"epoch": len(history), **{
                f"{stage}/validation/{k}": v for k, v in value.items() if isinstance(v, (int, float))},
                **{f"{stage}/validation/{c}_mae": v for c, v in value["criterion_mae"].items()},
                **{f"{stage}/validation/{band}_mae": v for band, v in value["band_mae"].items()}})
        return item

    for epoch in range(1, HEAD_EPOCHS + 1):
        head.train()
        for indices in np.array_split(rng.permutation(len(training)), len(training) // 32):
            loss = F.smooth_l1_loss(head(x[indices]), y[indices], reduction="none")
            loss = (loss * weights[indices]).sum() / weights[indices].sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite head loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        item = log("head", epoch, validation(head, dev_x, dev_y))
        if best_head is None or item["objective"] < best_head["objective"]:
            best_head = item
            head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(head_state)
    del x, dev_x, optimizer

    encoder.requires_grad_(True)
    probe = list(encoder.parameters())[1]
    initial = probe.detach().clone()
    optimizer = torch.optim.AdamW([{"params": encoder.parameters(), "lr": 1e-5},
                                   {"params": head.parameters(), "lr": 8e-5}],
                                  weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    rng = np.random.default_rng(SEED)
    best_joint, updates = None, 0
    checkpoint = output / "model.safetensors"
    for epoch in range(1, JOINT_EPOCHS + 1):
        encoder.config._attn_implementation = "sdpa"
        encoder.train()
        head.train()
        order = rng.permutation(len(tokens)).tolist()
        order = [i for start in range(0, len(order), 64)
                 for i in sorted(order[start:start + 64], key=lambda i: len(tokens[i][0]))]
        losses = []
        for offset in range(0, len(order), 16):
            block = order[offset:offset + 16]
            optimizer.zero_grad(set_to_none=True)
            block_weight = weights[block].sum()
            for start in range(0, len(block), 4):
                indices = block[start:start + 4]
                with torch.autocast("cuda", dtype=torch.float16):
                    guess = head(pool(encoder, *batch(tokenizer, tokens, indices, device)))
                    loss = F.smooth_l1_loss(guess.float(), y[indices], reduction="none")
                    loss = (loss * weights[indices]).sum() / block_weight
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite joint loss")
                scaler.scale(loss).backward()
                losses.append(float(loss.detach()) * len(block) / len(indices))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([*encoder.parameters(), *head.parameters()], 1.)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= previous_scale)
        encoder.config._attn_implementation = "eager"
        result = validation(head, features(encoder, tokenizer, dev_tokens, device), dev_y)
        item = log("joint", epoch, {**result, "training_loss": float(np.mean(losses)), "updates": updates})
        if best_joint is None or item["objective"] < best_joint["objective"]:
            state = {f"{prefix}.{k}": v.detach().cpu().contiguous()
                     for prefix, model in (("encoder", encoder), ("head", head))
                     for k, v in model.state_dict().items()}
            save_file(state, str(checkpoint.with_suffix(".tmp")))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            best_joint = item
    if not updates or torch.equal(initial, probe):
        raise ValueError("No encoder update was verified")
    receipt = {"status": "completed", "model": MODEL, "revision": REVISION, "scorer_format": FORMAT,
               "target_blind": True, "actual_encoder_finetune_selected": True,
               "training_records": len(training), "validation_records": len(development),
               "training_records_sha256": records_digest(training),
               "validation_records_sha256": records_digest(development),
               "base_sha256": BASE_SHA, "checkpoint_sha256": sha(checkpoint),
               "head_selected": best_head, "joint_selected": best_joint, "test_evaluated": False,
               "source_sha256": sha(Path(__file__)), "wandb_run_id": run.id if run else None}
    write(output / "receipt.json", receipt)
    return receipt


def predict(checkpoint, rows, device):
    encoder, head, tokenizer = load_base(device, checkpoint)
    tokens = encode(tokenizer, rows)
    with torch.no_grad():
        values = rounded(head(features(encoder, tokenizer, tokens, device)).cpu().numpy())
    return {row["id"]: dict(zip(CRITERIA, value.tolist())) for row, value in zip(rows, values)}


def predict_blind(source, output, destination, device):
    checkpoint = output / "model.safetensors"
    receipt = read(output / "receipt.json")
    if receipt["status"] != "completed" or sha(checkpoint) != receipt["checkpoint_sha256"]:
        raise ValueError("A frozen, verified checkpoint is required")
    if destination.exists():
        raise FileExistsError(destination)
    rows = blind_data(source)
    scores = predict(checkpoint, rows, device)
    write(destination, {"inputs_sha256": read(MANIFESTS / "blind-lock.json")["inputs_sha256"],
                        "checkpoint_sha256": sha(checkpoint), "predictions": scores})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    predict_blind(args.source_dir, args.output, args.predictions, args.device)


if __name__ == "__main__":
    main()
