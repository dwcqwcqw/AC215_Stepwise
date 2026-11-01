"""Actual pinned-model local probe: masked targets, gradients, update and reload."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, set_seed
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
    from .criterion_scoring import encode
    from .optimize import frozen_data
    from .optimization_loss import collate, completion_loss

    torch.set_num_threads(2)
    set_seed(215)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path('ms3/config-subset.json').read_text())
    _, training, _, _ = frozen_data('runtime/ms3/subset-data',
        json.loads(Path('ms3/finetune-4b.json').read_text()))
    row = min((r for r in training if len(r['essay'].split()) >= 150), key=lambda r: len(r['essay']))
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    feature = encode(tokenizer, row, 'GRA', 2048)
    (output / 'plan.json').write_text(json.dumps({'model': config['model'],
        'revision': config['revision'], 'training_example_sha256': hashlib.sha256(row['id'].encode()).hexdigest(),
        'criterion': 'GRA', 'input_length': len(feature['input_ids']), 'device': args.device,
        'precision': 'float32', 'steps': 3, 'scope': 'Pipeline diagnostic, not a quality experiment'}, indent=2))
    if args.device == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('Requested MPS is unavailable')
        torch.mps.set_per_process_memory_fraction(.65)
    started = time.monotonic()
    print(json.dumps({'event': 'loading_pinned_model', 'device': args.device}), flush=True)
    base = Qwen3_5ForCausalLM.from_pretrained(config['model'], revision=config['revision'],
        torch_dtype=torch.float32, local_files_only=True,
        attn_implementation='eager').to(args.device)
    base.config.use_cache = False
    base_parameter = next(base.parameters())
    base_before = base_parameter.detach().clone()
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.,
        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable, lr=2e-4)
    batch = {k: v.to(args.device) for k, v in collate([feature], tokenizer.pad_token_id).items()}
    losses = []
    for step in range(3):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = completion_loss(model, batch)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite local loss')
        loss.backward()
        gradients = [p.grad for p in trainable if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError('Missing or nonfinite adapter gradients')
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        print(json.dumps({'event': 'actual_local_gradient_step', 'step': step + 1,
                          'loss': losses[-1], 'elapsed_seconds': time.monotonic() - started}), flush=True)
    changed = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(before[n], p.detach())]
    if not changed or not torch.equal(base_before, base_parameter.detach()):
        raise ValueError('Adapter did not update or frozen base changed')
    model.eval()
    with torch.inference_mode():
        _, outputs = completion_loss(model, batch, return_outputs=True)
        reference = outputs.logits.detach().cpu().clone()
    model.save_pretrained(output / 'adapter')
    expected_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    model = PeftModel.from_pretrained(model.unload(), output / 'adapter', is_trainable=False).eval()
    actual_state = get_peft_model_state_dict(model)
    if set(expected_state) != set(actual_state) or not all(torch.equal(expected_state[k], actual_state[k].detach().cpu()) for k in expected_state):
        raise ValueError('Adapter weights changed during save/reload')
    with torch.inference_mode():
        after_loss, outputs = completion_loss(model, batch, return_outputs=True)
        difference = float((reference - outputs.logits.detach().cpu()).abs().max())
    if difference > 1e-4:
        raise ValueError('Reload changes fixed-input logits')
    receipt = {'status': 'passed', 'device': args.device, 'precision': 'float32',
        'optimizer_steps': 3, 'losses': losses, 'loss_after_reload': float(after_loss.cpu()),
        'changed_trainable_tensors': len(changed), 'trainable_parameters': sum(p.numel() for p in trainable),
        'frozen_base_unchanged': True, 'adapter_roundtrip_exact': True, 'reload_max_logit_difference': difference,
        'elapsed_seconds': time.monotonic() - started, 'new_cloud_spend_usd': 0,
        'scope': 'One training example / one criterion diagnostic; not 16-example fit or accuracy'}
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
