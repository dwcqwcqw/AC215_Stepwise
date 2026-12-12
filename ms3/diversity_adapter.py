"""Fit a small adapter on the diverse arm of the registered benchmark."""
import argparse
import json
from pathlib import Path
import random
import re

from . import diversity_benchmark as benchmark
from . import qwen_numeric as numeric
from .data import CRITERIA
from .local_baseline import rounded
from .qwen_evaluate import adapter_update_proof, eligible
from .validation import summarize

ATTENTION = {
    "qwen": r"layers\.(\d+)\.self_attn\.(q_proj|v_proj)",
    "deepseek": r"layers\.(\d+)\.self_attn\.(q_proj|v_proj)",
    "modernbert": r"layers\.(\d+)\.attn\.Wqkv",
    "deberta": r"encoder\.layer\.(\d+)\.attention\.self\.(query_proj|value_proj)",
    "flan": r"encoder\.block\.(\d+)\.layer\.0\.SelfAttention\.(q|v)",
}


def attention_targets(model, name):
    choices = []
    for path, _ in model.named_modules():
        match = re.fullmatch(ATTENTION[name], path)
        if match:
            choices.append((int(match[1]), path))
    if not choices:
        raise ValueError("Could not identify the last attention block")
    last = max(layer for layer, _ in choices)
    return [path for layer, path in choices if layer == last]


def run(root, name, device="mps", freeze_dropout=False):
    import joblib
    import numpy as np
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    import torch
    from transformers import set_seed
    import wandb

    _, training, development = benchmark.locked_data(root)
    source = root/name
    head_receipt = json.loads((source/"result.json").read_text())
    if (head_receipt["model"], head_receipt["revision"]) != benchmark.MODELS[name]:
        raise ValueError("Head checkpoint model differs")
    estimator = joblib.load(source/"diverse-head.joblib")
    features = np.load(source/"features.npy")
    output = root/(f"{name}-lora-eval" if freeze_dropout else f"{name}-lora")
    output.mkdir(exist_ok=False)
    set_seed(215)
    torch.set_num_threads(2)
    if device == "mps":
        torch.mps.set_per_process_memory_fraction(.60)
    if name == "qwen":
        tokenizer, causal_model = numeric.load_base(device)
        model = causal_model.model
        del causal_model
    else:
        tokenizer, model = benchmark.load_backbone(root, name, device)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    targets = attention_targets(model, name)
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0, target_modules=targets)
    model = get_peft_model(model, config)

    # The existing numeric head reconstructs the fitted scaler and ridge
    # coefficients. Use this benchmark's common backbone pooling locally.
    numeric.pooled_features = benchmark.pooled
    scorer = numeric.build_numeric_scorer(model, estimator).to(device).eval()
    adapters = [p for p in model.parameters() if p.requires_grad]
    if not adapters or any(".lora_" not in n for n,p in model.named_parameters() if p.requires_grad):
        raise ValueError("Unexpected trainable backbone weights")
    initial_adapter = get_peft_model_state_dict(model)
    if any(torch.count_nonzero(t).item() for n,t in initial_adapter.items() if ".lora_B." in n):
        raise ValueError("LoRA warm start is not zero")
    check_rows = development[:8]
    with torch.inference_mode():
        x, mask = numeric.batch_inputs(tokenizer, check_rows, device)
        warm = scorer(x, mask).cpu().numpy()
    expected = estimator.predict(features[512:520])
    warm_error = float(np.abs(warm-expected).max())
    if warm_error > 2e-4 or not np.isfinite(warm).all():
        raise ValueError(f"Warm start differs by {warm_error}")
    optimizer = torch.optim.AdamW([
        {"params": adapters, "lr": 2e-4},
        {"params": list(scorer.head.parameters()), "lr": 1e-5},
    ], weight_decay=.01)
    settings = {
        "benchmark_plan_sha256": benchmark.sha(root/"plan.json"),
        "source_sha256": benchmark.sha(Path(__file__)),
        "model": head_receipt["model"], "revision": head_receipt["revision"],
        "targets": targets, "optimizer_steps": 16, "effective_batch_size": 8,
        "rank": 8, "device": device, "frozen_backbone_dropout_disabled": freeze_dropout,
        "warm_start_max_error": warm_error, "test_evaluated": False,
    }
    benchmark.write_json(output/"run-plan.json", settings)
    tracking = wandb.init(project="stepwise-ms3", entity="bel472-kkr", mode="offline", dir=str(output),
                         name=f"{name}-diverse-lora16"+("-eval" if freeze_dropout else ""), group="ms3-backbone-diversity-20261107",
                         config=settings)
    try:
        order = random.Random(215).sample(range(len(training)), 128)
        loss_history = []
        for step in range(16):
            scorer.train()
            if freeze_dropout:
                model.eval()
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for offset in range(0, 8, 2):
                subset = [training[i] for i in order[step*8+offset:step*8+offset+2]]
                batch, mask = numeric.batch_inputs(tokenizer, subset, device)
                y = torch.tensor([[r["labels"][c] for c in CRITERIA] for r in subset], device=device)
                loss = torch.nn.functional.smooth_l1_loss(scorer(batch, mask), y)/4
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite adapter loss")
                loss.backward()
                loss_value += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(adapters + list(scorer.head.parameters()), 1, error_if_nonfinite=True)
            optimizer.step()
            loss_history.append({"step": step+1, "smooth_l1": loss_value})
            tracking.log({"training/step": step+1, "training/loss": loss_value})
            print(name, "adapter step", step+1, round(loss_value, 5), flush=True)
        scorer.eval()
        values = []
        with torch.inference_mode():
            for start in range(0,len(development),4):
                batch, mask = numeric.batch_inputs(tokenizer, development[start:start+4], device)
                values.extend(scorer(batch, mask).cpu().numpy())
        values = np.array(values)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite development predictions")
        metrics = summarize(development, [dict(zip(CRITERIA,v.tolist())) for v in rounded(values)])
        state = {k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(model).items()}
        proof = adapter_update_proof(config.to_dict(), {k:v.numpy() for k,v in state.items()})
        if not proof["selected_encoder_update_present"]:
            raise ValueError("Effective adapter weights did not update")
        save_file(state,str(output/"adapter.safetensors"))
        save_file({k:v.detach().cpu().contiguous() for k,v in scorer.head.state_dict().items()},
                  str(output/"head.safetensors"))
        set_peft_model_state_dict(model,load_file(str(output/"adapter.safetensors")))
        scorer.head.load_state_dict(load_file(str(output/"head.safetensors")))
        with torch.inference_mode():
            batch,mask = numeric.batch_inputs(tokenizer,development[:4],device)
            reload_error = float(np.abs(scorer(batch,mask).cpu().numpy()-values[:4]).max())
        if reload_error > 2e-4:
            raise ValueError("Adapter reload differs")
        initial = head_receipt["diverse"]
        regression = {c: metrics["by_criterion"][c]["mae"]-initial["by_criterion"][c]["mae"] for c in CRITERIA}
        gain = initial["selection_mae"]-metrics["selection_mae"]
        selected = bool(eligible(metrics) and gain >= .03 and max(regression.values()) <= .10)
        result = {**settings, "trained_samples": len(order), "initial": initial, "step16": metrics,
                  "training_loss": loss_history, "development_gain": gain, "criterion_regressions": regression, "adapter_selected": selected,
                  "adapter_proof": proof, "reload_max_error": reload_error, "wandb_offline_id": tracking.id}
        tracking.log({"development/baseline_mae": initial["selection_mae"],
                      "development/step16_mae": metrics["selection_mae"], "development/adapter_selected": selected})
        benchmark.write_json(output/"result.json",result)
        print(name, "adapter result", initial["selection_mae"], metrics["selection_mae"], selected,flush=True)
    except BaseException:
        tracking.finish(exit_code=1)
        raise
    else:
        tracking.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default=benchmark.DEFAULT_ROOT)
    parser.add_argument("--model",choices=benchmark.MODELS,required=True)
    parser.add_argument("--device", choices=["mps","cuda"], default="mps")
    parser.add_argument("--freeze-dropout", action="store_true")
    args = parser.parse_args()
    run(Path(args.root), args.model, args.device, args.freeze_dropout)
