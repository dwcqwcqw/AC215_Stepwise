"""Batched decoder-only generation with left padding and unchanged scoring prompts."""
import json
import re
import time

from .train import messages


def batch_inputs(tokenizer, rows):
    previous = tokenizer.padding_side
    try:
        tokenizer.padding_side = 'left'
        return tokenizer.apply_chat_template([messages(r) for r in rows],
            add_generation_prompt=True, enable_thinking=False, padding=True,
            return_tensors='pt', return_dict=True)
    finally:
        tokenizer.padding_side = previous


def predict_batch(model, tokenizer, rows, max_length=1536):
    import torch
    inputs = batch_inputs(tokenizer, rows).to(model.device)
    width = inputs['input_ids'].shape[1]
    if width + 64 > max_length:
        raise ValueError('Frozen validation batch exceeds generation context limit')
    started = time.monotonic()
    with torch.inference_mode():
        outputs = model.generate(**inputs, do_sample=False, max_new_tokens=64,
                                 use_cache=True, pad_token_id=tokenizer.pad_token_id)
    elapsed = round((time.monotonic() - started) * 1000)
    results = []
    for output in outputs:
        text = tokenizer.decode(output[width:], skip_special_tokens=True)
        try:
            match = re.search(r'\{[^{}]*\}', text)
            prediction = json.loads(match.group()) if match else None
        except (ValueError, AttributeError):
            prediction = None
        results.append({'prediction': prediction, 'output': text,
                        'batch_latency_ms': elapsed, 'generation_batch_size': len(rows)})
    return results
