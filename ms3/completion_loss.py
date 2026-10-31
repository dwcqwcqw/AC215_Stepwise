"""Exact causal completion loss without allocating vocabulary logits for masked tokens."""


def completion_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
    import torch
    from torch.nn import functional as F

    labels = inputs['labels']
    # A logit at position t predicts the label at t+1, including the answer's first token.
    targets = F.pad(labels[:, 1:], (0, 1), value=-100)
    positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
    if not positions.numel():
        raise ValueError('A completion batch must contain at least one target token')
    outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'},
                    logits_to_keep=positions, use_cache=False)
    selected = targets.index_select(1, positions).to(outputs.logits.device)
    denominator = num_items_in_batch if num_items_in_batch is not None else (selected != -100).sum()
    loss = F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
                           selected.reshape(-1), ignore_index=-100, reduction='sum') / denominator
    return (loss, outputs) if return_outputs else loss
