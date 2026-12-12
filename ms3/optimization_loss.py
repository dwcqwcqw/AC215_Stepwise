"""Score-weighted causal completion CE with exact accumulated-weight normalization."""
import json
import re


def encode(tokenizer, row, max_length, score_weight=1):
    from .train import messages
    prefix = tokenizer.apply_chat_template(messages(row), add_generation_prompt=True,
                                          enable_thinking=False, return_dict=True)['input_ids']
    answer = json.dumps(row['labels'], separators=(',', ':')) + tokenizer.eos_token
    target = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    spans = [m.span(1) for m in re.finditer(r':(-?\d+(?:\.\d+)?)', answer)]
    if len(spans) != 4:
        raise ValueError('Require exactly four numeric score spans')
    weights = [float(score_weight) if any(a < end and b > start for start, end in spans) else 1.
               for a, b in target['offset_mapping']]
    ids = prefix + target['input_ids']
    if len(ids) > max_length:
        raise ValueError('A frozen experiment record exceeds context; refusing to silently exclude it')
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'labels': [-100] * len(prefix) + target['input_ids'],
            'score_weights': [0.] * len(prefix) + weights}


def collate(features, pad_token_id):
    import torch
    length = max(len(f['input_ids']) for f in features)
    fill = {'input_ids': pad_token_id, 'attention_mask': 0, 'labels': -100, 'score_weights': 0.}
    return {k: torch.tensor([f[k] + [v] * (length - len(f[k])) for f in features]) for k, v in fill.items()}


def weighted_items(batches, device):
    return sum((b['score_weights'][:, 1:] * b['labels'][:, 1:].ne(-100)).sum()
               for b in batches).to(device)


def completion_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
    import torch
    from torch.nn import functional as F
    targets = F.pad(inputs['labels'][:, 1:], (0, 1), value=-100)
    weights = F.pad(inputs['score_weights'][:, 1:], (0, 1), value=0.) * targets.ne(-100)
    positions = targets.ne(-100).any(dim=0).nonzero(as_tuple=True)[0]
    if not positions.numel():
        raise ValueError('No supervised completion tokens')
    outputs = model(**{k: v for k, v in inputs.items() if k not in ('labels', 'score_weights')},
                    logits_to_keep=positions, use_cache=False)
    selected = targets.index_select(1, positions).to(outputs.logits.device)
    selected_weights = weights.index_select(1, positions).to(outputs.logits.device)
    losses = F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
                             selected.reshape(-1), ignore_index=-100, reduction='none')
    denominator = num_items_in_batch if num_items_in_batch is not None else selected_weights.sum()
    loss = (losses * selected_weights.reshape(-1)).sum() / denominator
    return (loss, outputs) if return_outputs else loss


def trainer_class():
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True
            if self.accelerator.num_processes != 1:
                raise ValueError('Require one training process')

        def _get_num_items_in_batch(self, batch_samples, device):
            return weighted_items(batch_samples, device)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return completion_loss(model, inputs, return_outputs, num_items_in_batch)

    return WeightedTrainer
