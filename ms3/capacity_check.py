"""Check the pinned 4B architecture and score tokenization without model weights or GPU."""
import argparse
import json
from pathlib import Path


def check(data=None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM
    from .optimization_loss import encode, collate

    config = json.loads(Path('ms3/capacity-4b.json').read_text())
    base = json.loads(Path(config['base_config']).read_text())
    architecture = AutoConfig.from_pretrained(base['model'], revision=base['revision'])
    text = architecture.text_config
    assert text.num_hidden_layers == config['expected_adapted_layers'] == 32
    assert config['variants'] == ['b']
    assert config['microbatch_size'] * config['gradient_accumulation_steps'] == 8
    assert config['variant_timeout_seconds'] <= 2400
    assert config['total_worker_timeout_seconds'] <= 2700
    with torch.device('meta'):
        model = get_peft_model(Qwen3_5ForCausalLM(text), LoraConfig(
            r=config['lora_r'], lora_alpha=config['lora_alpha'],
            target_modules='all-linear', task_type='CAUSAL_LM'))
    names = [n for n, m in model.named_modules() if hasattr(m, 'lora_A')]
    blocks = {int(n.split('.layers.')[1].split('.')[0]) for n in names if '.layers.' in n}
    assert blocks == set(range(32))
    tokenizer = AutoTokenizer.from_pretrained(base['model'], revision=base['revision'])
    tokenizer.pad_token = tokenizer.eos_token
    row = {'prompt': 'Discuss the advantages and disadvantages of distance learning.',
           'essay': 'Distance learning is useful, but students also need to meet other students.',
           'labels': {'TR': 4.5, 'CC': 6, 'LR': 7.5, 'GRA': 9}}
    values = [encode(tokenizer, row, base['max_length'], weight) for weight in (1, 5)]
    batch = collate(values, pad_token_id=tokenizer.pad_token_id)
    assert batch['input_ids'].shape[0] == 2
    assert all(w == 0 for label, w in zip(values[1]['labels'], values[1]['score_weights']) if label == -100)
    assert any(w == 5 for w in values[1]['score_weights'])
    checked_rows = 1
    if data:
        from .optimize import frozen_data
        _, training, validation, _ = frozen_data(data, config)
        for sample in training + validation:
            encode(tokenizer, sample, base['max_length'], 1)
        checked_rows = len(training) + len(validation)
    return {'model': base['model'], 'revision': base['revision'],
            'meta_model_adapter_layers': len(blocks),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'pinned_tokenizer_completion_and_weights': 'passed',
            'encoded_records': checked_rows,
            'effective_batch_and_runtime_bounds': 'passed',
            'full_model_weights_downloaded': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data')
    print(json.dumps(check(parser.parse_args().data)))
