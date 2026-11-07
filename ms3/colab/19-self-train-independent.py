# @title 19 · Train our own MLP and MoE from ModernBERT-base
# Run the setup and Writing9 reconstruction cells first, then this section.
import copy
import gc
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, ModernBertConfig
from ms3.local_baseline import rounded
from ms3.validation import records_digest
from ms3.writing9_diverse import label_values

targeted_criteria = ("TR", "CC", "LR", "GRA")
full_train = list({row["id"]:row for row in [*diverse,*control]}.values())
full_dev = development
full_train_families = {r["family"] for r in full_train}
full_dev_families = {r["family"] for r in full_dev}
FULL_TRAIN_SHA = '1dfe8c21d9f76b86c67e911fc04f52fbc0416ca0a61edd02d698296c51f5990e'
FULL_DEV_SHA = '7609e579504e287ede33162fe724fa1a7f52fbd0c961c286ee3821ee8cc6e6d5'


class TargetedMoEHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.experts=nn.ModuleList([
            nn.Sequential(nn.Linear(width,256),nn.GELU(),nn.Dropout(.1),
                          nn.Linear(256,256),nn.GELU()) for _ in range(4)
        ])
        self.gates=nn.ModuleList([nn.Linear(width,4) for _ in range(4)])
        self.outputs=nn.ModuleList([nn.Linear(256,1) for _ in range(4)])

    def forward(self, representation):
        features=torch.stack([expert(representation) for expert in self.experts],dim=1)
        weights=torch.stack([gate(representation).softmax(-1) for gate in self.gates],dim=1)
        mixed=torch.einsum("bte,bed->btd",weights,features)
        return torch.cat([output(mixed[:,i]) for i,output in enumerate(self.outputs)],dim=-1)+4.5


def moe_frozen_features(encoder, tokenizer, rows):
    features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),8):
            subset=rows[start:start+8]
            batch, truncated=token_batch(tokenizer,subset,1024,"only_second",pad_multiple=8)
            assert not any(truncated), "An essay in this split exceeded the context limit"
            mask=torch.tensor([[p==1 for p in batch.sequence_ids(i)] for i in range(len(subset))],
                              device="cuda")
            hidden=encoder(input_ids=batch["input_ids"].cuda(),
                           attention_mask=batch["attention_mask"].cuda()).last_hidden_state
            features.append(((hidden*mask[...,None]).sum(1)/mask.sum(1)[:,None]).cpu())
    # The cached features serve as inputs to a new autograd graph.
    return torch.cat(features,dim=0).to("cuda")


def moe_targets(rows):
    return np.array([[r["labels"][c] for c in targeted_criteria] for r in rows],dtype=np.float32)


def moe_metrics(values, reference):
    predicted=rounded(np.asarray(values))
    assert predicted.shape==reference.shape and np.isfinite(predicted).all()
    error=np.abs(predicted-reference)
    masks=(reference<6,(reference>=6)&(reference<7.5),reference>=7.5)
    by_band={name:float(error[mask].mean()) if mask.any() else None
             for name,mask in zip(("low","mid","high"),masks)}
    criterion={c:float(error[:,i].mean()) for i,c in enumerate(targeted_criteria)}
    weak=[criterion["LR"],criterion["GRA"],by_band["mid"],by_band["high"]]
    return {"macro_mae":float(error.mean()),"criterion_mae":criterion,"band_mae":by_band,
            "band_n":{k:int(mask.sum()) for k,mask in zip(by_band,masks)},
            "weak_mae":float(np.mean(weak)) if all(x is not None for x in weak) else None}


def model_validation(encoder, head, tokenizer):
    encoder.eval()
    head.eval()
    features = moe_frozen_features(encoder, tokenizer, full_dev)
    with torch.inference_mode():
        return moe_metrics(head(features).cpu().numpy(), moe_targets(full_dev))


def tokenize_full_training(tokenizer):
    encoded = tokenizer(
        [r["prompt"] for r in full_train], [r["essay"] for r in full_train],
        truncation=False,
    )
    assert max(map(len, encoded["input_ids"])) <= 1024
    tokens = [{"input_ids": ids, "attention_mask": mask}
              for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])]
    masks = [[int(part == 1) for part in encoded.sequence_ids(i)] for i in range(len(tokens))]
    assert all(any(mask) for mask in masks)
    return tokens, masks


def padded_training_batch(tokenizer, tokens, masks, indices):
    batch = tokenizer.pad([tokens[i] for i in indices], padding=True,
                          pad_to_multiple_of=8, return_tensors="pt")
    length = batch["input_ids"].shape[1]
    essay_mask = torch.tensor(
        [masks[i] + [0] * (length - len(masks[i])) for i in indices], device="cuda",
    )
    return batch.to("cuda"), essay_mask


def current_moe_scores(encoder, head, batch, mask):
    hidden = encoder(**batch).last_hidden_state
    essay_mean = (hidden * mask[..., None]).sum(1) / mask.sum(1)[:, None]
    return head(essay_mean)


def save_full_checkpoint(path, encoder, head):
    tensors = {f"encoder.{k}": v.detach().cpu().contiguous() for k,v in encoder.state_dict().items()}
    tensors.update({f"head.{k}": v.detach().cpu().contiguous() for k,v in head.state_dict().items()})
    temp = path.with_suffix(".tmp")
    save_file(tensors, str(temp))
    temp.replace(path)


def restore_blind_inputs(registry, dataset_lock):
    """Read only the registered question and essay fields from pinned Writing9."""
    restored = {}
    for split in sorted({split for split, _ in registry.values()}):
        filename = f"data/{split}.jsonl"
        source = Path(hf_hub_download(
            dataset_lock["dataset"], filename, repo_type="dataset",
            revision=dataset_lock["revision"], token=False,
        ))
        if bench.sha(source) != dataset_lock["files"][filename]["sha256"]:
            raise ValueError(f"Writing9 source checksum differs for {split}")

        remaining = {row_id for row_id, (source_split, _) in registry.items()
                     if source_split == split}
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                row_id = row["id"]
                if row_id in remaining:
                    restored[row_id] = {
                        "id": row_id,
                        "family": registry[row_id][1],
                        "prompt": row["question"].strip(),
                        "essay": row["essay"].strip(),
                    }
                    remaining.remove(row_id)
                    if not remaining:
                        break
        if remaining:
            raise ValueError(f"Missing {len(remaining)} registered essays in {split}")
    return [restored[row_id] for row_id in registry]


def restore_verified_json(path, value, expected_sha256):
    """Recreate the archived bytes and refuse a different existing file."""
    content = (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"Reconstructed checksum differs for {path.name}")
    if path.exists():
        if bench.sha(path) != expected_sha256:
            raise ValueError(f"Existing checksum differs for {path.name}")
    else:
        path.write_bytes(content)


def restore_holdout_references(registry, dataset_lock):
    """Load scores for the frozen IDs after predictions have been recorded."""
    references = {}
    for split in sorted({split for split, _ in registry.values()}):
        remaining = {row_id for row_id, (source_split, _) in registry.items()
                     if source_split == split}
        source = Path(hf_hub_download(
            dataset_lock["dataset"], f"data/{split}.jsonl", repo_type="dataset",
            revision=dataset_lock["revision"], token=False, local_files_only=True,
        ))
        # restore_blind_inputs already checked the checksum of this pinned file.
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                row_id = row["id"]
                if row_id in remaining:
                    references[row_id] = label_values(row)
                    remaining.remove(row_id)
                    if not remaining:
                        break
        if remaining:
            raise ValueError(f"Missing reference scores for {len(remaining)} essays in {split}")
    return {row_id: references[row_id] for row_id in registry}


def tensor_group(weights, prefix):
    return {k.removeprefix(prefix):v for k,v in weights.items() if k.startswith(prefix)}


def token_batch(tok, rows, limit, mode, essay_only=False, pad_multiple=None):
    essays = [r["essay"] for r in rows]
    texts = (essays,) if essay_only else ([r["prompt"] for r in rows],essays)
    lengths = [len(row) for row in tok(*texts, truncation=False)["input_ids"]]
    batch = tok(*texts,truncation=mode,max_length=limit,padding=True,
                pad_to_multiple_of=pad_multiple,return_tensors="pt")
    return batch, [n > limit for n in lengths]


self_root = ROOT / "self-modernbert-20261107"
self_root.mkdir(exist_ok=True)
self_base_repo = "answerdotai/ModernBERT-base"
self_base_revision = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
self_base_sha = "340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9"
self_cohort_lock_sha = "248203f1e92e1f1a74d38e903d55722774d52aa8996de65e816c120b96610d51"
self_policy = {
    "seed": 318, "head_epochs": 12, "joint_epochs": 3,
    "head_batch": 32, "microbatch": 4, "accumulation": 4,
    "warmup_lr": .001, "encoder_lr": 1e-5, "joint_head_lr": 8e-5,
    "trait_weights": [1., 1., 1., 1.5],
    "low_mid_weight": 1.25,
    "selection": "Lowest validation mean of macro MAE, grammar MAE, low-band MAE and mid-band MAE",
}
assert len(full_train) == 460 and len(full_dev) == 256
assert records_digest(full_train) == FULL_TRAIN_SHA
assert records_digest(full_dev) == FULL_DEV_SHA
assert full_train_families.isdisjoint(full_dev_families)


class StepwiseMLPHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 1376), nn.GELU(), nn.Dropout(.1), nn.Linear(1376,4))

    def forward(self, values):
        return self.layers(values) + 4.5


def self_base_encoder():
    filenames = ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "model.safetensors")
    files = {name: Path(hf_hub_download(self_base_repo, name,
                                      revision=self_base_revision, token=False)) for name in filenames}
    assert bench.sha(files["model.safetensors"]) == self_base_sha
    folder = files["config.json"].parent
    config = ModernBertConfig.from_json_file(str(files["config.json"]))
    config.reference_compile = False
    encoder = AutoModel.from_pretrained(folder, config=config, attn_implementation="eager",
                                        local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "right"
    return encoder.cuda().eval(), tokenizer


def initialize_self_head(arm, width):
    torch.manual_seed(self_policy["seed"])
    head = StepwiseMLPHead(width) if arm == "MLP" else TargetedMoEHead(width)
    return head.cuda()


def own_eval_features(head, features, targets):
    head.eval()
    with torch.inference_mode():
        values = head(features).cpu().numpy()
    return moe_metrics(values, targets)


def own_objective(metrics):
    return float(np.mean([metrics["macro_mae"], metrics["criterion_mae"]["GRA"],
                          metrics["band_mae"]["low"], metrics["band_mae"]["mid"]]))


def fit_self_head(arm, base_encoder, tokenizer, train_features, dev_features, tokens, masks):
    # New parameters for this arm. Only the pinned language encoder supplies pretrained weights.
    head = initialize_self_head(arm, base_encoder.config.hidden_size)
    head_count = sum(p.numel() for p in head.parameters())
    labels = torch.as_tensor(moe_targets(full_train), device="cuda")
    dev_labels = moe_targets(full_dev)
    weights = torch.as_tensor(self_policy["trait_weights"], device="cuda") * (
        1 + (self_policy["low_mid_weight"] - 1) * (labels < 7.5))
    history = []
    winner = None
    head_state = None
    optimizer = torch.optim.AdamW(head.parameters(), lr=self_policy["warmup_lr"], weight_decay=.01)
    rng = np.random.default_rng(self_policy["seed"])
    for epoch in range(1, self_policy["head_epochs"] + 1):
        head.train()
        order = rng.permutation(len(labels))
        for start in range(0, len(order), self_policy["head_batch"]):
            i = order[start:start + self_policy["head_batch"]]
            residual = F.smooth_l1_loss(head(train_features[i]), labels[i], reduction="none")
            loss = (residual * weights[i]).sum() / weights[i].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result = own_eval_features(head, dev_features, dev_labels)
        item = {"stage":"head", "epoch":epoch, "objective":own_objective(result), **result}
        history.append(item)
        if winner is None or item["objective"] < winner["objective"]:
            winner = item
            head_state = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    assert head_state is not None
    head.load_state_dict(head_state)
    print("SELF_HEAD_READY", arm, head_count, "selected_head_epoch", winner["epoch"],
          "validation", round(winner["objective"],4), flush=True)

    encoder = copy.deepcopy(base_encoder).requires_grad_(True)
    encoder_params = list(encoder.parameters())
    head_params = list(head.parameters())
    reference_parameter = encoder_params[1].detach().clone()
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": self_policy["encoder_lr"]},
        {"params": head_params, "lr": self_policy["joint_head_lr"]},
    ], weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=256.)
    rng = np.random.default_rng(self_policy["seed"])
    torch.manual_seed(self_policy["seed"])
    chosen_joint = None
    actual_updates = 0
    micro = self_policy["microbatch"]
    batch_size = micro * self_policy["accumulation"]
    checkpoint = self_root / f"{arm.lower()}-selected.safetensors"
    for epoch in range(1, self_policy["joint_epochs"] + 1):
        encoder.config._attn_implementation = "sdpa"
        encoder.train()
        head.train()
        order = rng.permutation(len(labels)).tolist()
        # Group similar lengths within each shuffled window.
        order = [i for start in range(0, len(order), 64)
                 for i in sorted(order[start:start + 64], key=lambda i: len(tokens[i]["input_ids"]))]
        losses = []
        for offset in range(0, len(order), batch_size):
            block = order[offset:offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(block), micro):
                i = block[start:start + micro]
                batch, mask = padded_training_batch(tokenizer, tokens, masks, i)
                with torch.autocast("cuda", dtype=torch.float16):
                    prediction = current_moe_scores(encoder, head, batch, mask)
                    residual = F.smooth_l1_loss(prediction, labels[i], reduction="none")
                    loss = (residual * weights[i]).sum() / weights[i].sum()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {arm} joint training loss")
                scaler.scale(loss * len(i) / len(block)).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(encoder_params + head_params, 1.)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            actual_updates += int(scaler.get_scale() >= previous_scale)

        encoder.config._attn_implementation = "eager"
        result = model_validation(encoder, head, tokenizer)
        item = {"stage":"joint", "epoch":epoch, "training_loss":float(np.mean(losses)),
                "objective":own_objective(result), "updates":actual_updates, **result}
        history.append(item)
        if chosen_joint is None or item["objective"] < chosen_joint["objective"]:
            save_full_checkpoint(checkpoint, encoder, head)
            chosen_joint = item
        print("SELF_JOINT_EPOCH", arm, epoch, "macro", round(item["macro_mae"],4),
              "GRA", round(item["criterion_mae"]["GRA"],4), "updates", actual_updates, flush=True)

    assert actual_updates > 0 and not torch.equal(encoder_params[1], reference_parameter)
    return {"head_parameters":head_count, "head_selected":winner, "joint_selected":chosen_joint,
            "encoder_updated":True, "history":history, "joint_updates":actual_updates,
            "checkpoint":checkpoint.name, "checkpoint_sha256":bench.sha(checkpoint)}


self_train_result_path = self_root / "training-result.json"
if self_train_result_path.exists():
    self_train_result = json.loads(self_train_result_path.read_text())
    assert self_train_result["policy"] == self_policy
    assert self_train_result["cohort_lock_sha256"] == self_cohort_lock_sha
    for arm in self_train_result["arms"].values():
        assert bench.sha(self_root / arm["checkpoint"]) == arm["checkpoint_sha256"]
else:
    torch.cuda.empty_cache()
    seed_encoder, seed_tokenizer = self_base_encoder()
    seed_encoder.requires_grad_(False)
    train_embeddings = moe_frozen_features(seed_encoder, seed_tokenizer, full_train)
    dev_embeddings = moe_frozen_features(seed_encoder, seed_tokenizer, full_dev)
    self_tokens, self_masks = tokenize_full_training(seed_tokenizer)
    trained_arms = {}
    for arm in ("MLP", "MoE"):
        trained_arms[arm] = fit_self_head(arm, seed_encoder, seed_tokenizer, train_embeddings,
                                        dev_embeddings, self_tokens, self_masks)
        gc.collect()
        torch.cuda.empty_cache()
    del seed_encoder, seed_tokenizer, train_embeddings, dev_embeddings
    self_train_result = {
        "arms":trained_arms, "policy":self_policy, "train_n":len(full_train), "dev_n":len(full_dev),
        "cohort_lock_sha256":self_cohort_lock_sha, "base_revision":self_base_revision,
        "base_sha256":self_base_sha, "train_sha256":FULL_TRAIN_SHA, "dev_sha256":FULL_DEV_SHA,
    }
    bench.write_json(self_train_result_path, self_train_result)

self_val_table = pd.DataFrame([
    {"Head":name, "Phase":phase, "Epoch":row["epoch"], "Macro":row["macro_mae"],
     "Grammar":row["criterion_mae"]["GRA"], "Low":row["band_mae"]["low"],
     "Mid":row["band_mae"]["mid"], "Selection metric":row["objective"]}
    for name,receipt in self_train_result["arms"].items()
    for phase,row in [("Frozen encoder",receipt["head_selected"]),
                      ("Joint fine-tuning",receipt["joint_selected"])]
])
display(self_val_table.round(4))
fig_own, ax_own = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
for axis,stage in zip(ax_own,("head","joint")):
    for name,receipt in self_train_result["arms"].items():
        rows=[r for r in receipt["history"] if r["stage"]==stage]
        axis.plot([r["epoch"] for r in rows],[r["objective"] for r in rows],"o-",label=name)
    axis.set(title="Frozen encoder" if stage=="head" else "Encoder and head fine-tuned",
             xlabel="Epoch",ylabel="Validation selection metric")
    axis.legend()
    axis.grid(alpha=.2)
plt.show()
# Compact receipt exposes only the immutable selection and validation results.
print("SELF_TRAIN_FROZEN",json.dumps({
    "cohort_lock_sha256":self_cohort_lock_sha, "training_sha256":bench.sha(self_train_result_path),
    "arms":{k:{n:v[n] for n in ("head_parameters","head_selected","joint_selected",
                               "joint_updates","checkpoint_sha256")}
            for k,v in self_train_result["arms"].items()},
},separators=(",",":")),flush=True)
