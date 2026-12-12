"""CPU proof for numeric spans, weighted gradients and actual Trainer accumulation."""
import copy
from functools import partial
import json
from pathlib import Path
import tempfile


def check():
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig, TrainingArguments
    from .optimization_loss import encode, collate, completion_loss, weighted_items, trainer_class
    torch.set_num_threads(2)
    torch.manual_seed(215)
    config = Qwen3_5TextConfig(vocab_size=97, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=['linear_attention', 'full_attention'],
        max_position_embeddings=128, pad_token_id=0, eos_token_id=2)
    reference = Qwen3_5ForCausalLM(config).train()
    selected = copy.deepcopy(reference)
    ids = torch.randint(3, 97, (2, 12))
    labels = ids.clone(); labels[0, :7] = -100; labels[1, :4] = -100; labels[1, 9:] = -100
    attention = torch.ones_like(ids); attention[1, 9:] = 0
    weights = torch.ones_like(ids, dtype=torch.float)
    weights[0, 8:10] = 5; weights[1, 5] = 3; weights *= labels.ne(-100)
    inputs = dict(input_ids=ids, attention_mask=attention, labels=labels, score_weights=weights)
    target = labels[:, 1:]
    losses = F.cross_entropy(reference(input_ids=ids, attention_mask=attention, use_cache=False)
        .logits[:, :-1].float().reshape(-1, 97), target.reshape(-1), reduction='none', ignore_index=-100)
    expected = (losses * weights[:, 1:].reshape(-1)).sum() / weights[:, 1:].sum()
    expected.backward()
    loss = completion_loss(selected, inputs)
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-6)
    loss.backward()

    def gradients():
        for (name, p), (_, q) in zip(reference.named_parameters(), selected.named_parameters()):
            if p.grad is None:
                assert q.grad is None
            else:
                torch.testing.assert_close(q.grad, p.grad, rtol=3e-4, atol=2e-6, msg=name)
    gradients()
    selected.zero_grad(set_to_none=True)
    batches = [{k: v[i:i+1] for k, v in inputs.items()} for i in range(2)]
    denominator = weighted_items(batches, torch.device('cpu'))
    for batch in batches:
        completion_loss(selected, batch, num_items_in_batch=denominator).backward()
    gradients()

    # Test the exact Trainer subclass, including its accumulation denominator path.
    trained = copy.deepcopy(reference); trained.zero_grad(set_to_none=True)
    optimizer = torch.optim.SGD(trained.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    with tempfile.TemporaryDirectory() as directory:
        trainer = trainer_class()(model=trained, args=TrainingArguments(output_dir=directory,
            max_steps=1, per_device_train_batch_size=1, gradient_accumulation_steps=2,
            use_cpu=True, report_to=[], save_strategy='no', disable_tqdm=True,
            max_grad_norm=0, remove_unused_columns=False, dataloader_pin_memory=False),
            train_dataset=[{k: v[i].tolist() for k, v in inputs.items()} for i in range(2)],
            data_collator=partial(collate, pad_token_id=0), optimizers=(optimizer, scheduler))
        trainer.train()
    for (name, p), (_, q) in zip(reference.named_parameters(), trained.named_parameters()):
        expected_parameter = p - .01 * p.grad if p.grad is not None else p
        torch.testing.assert_close(q, expected_parameter, rtol=3e-4, atol=2e-6, msg=name)

    base = json.loads(Path('ms3/config-subset.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(base['model'], revision=base['revision'])
    tokenizer.pad_token = tokenizer.eos_token
    row = dict(prompt='Should students learn science?', essay='Science develops useful skills.',
               labels=dict(TR=6., CC=6.5, LR=4., GRA=9.))
    feature = encode(tokenizer, row, 1536, score_weight=5)
    supervised = [(t, w) for t, w, label in zip(feature['input_ids'], feature['score_weights'], feature['labels']) if label != -100]
    numeric = tokenizer.decode([t for t, w in supervised if w == 5])
    assert numeric == '6.06.54.09.0', numeric
    assert all(w == 0 for w, label in zip(feature['score_weights'], feature['labels']) if label == -100)
    from .generation import batch_inputs, predict_batch
    from .train import messages
    probe_rows = [row, {**row, 'essay': row['essay'] * 4}]
    original_padding = tokenizer.padding_side
    batch = batch_inputs(tokenizer, probe_rows)
    assert tokenizer.padding_side == original_padding
    for i, example in enumerate(probe_rows):
        single = tokenizer.apply_chat_template(messages(example), add_generation_prompt=True,
            enable_thinking=False, return_dict=True)['input_ids']
        assert batch['input_ids'][i][batch['attention_mask'][i].bool()].tolist() == single

    class StubModel:
        device = torch.device('cpu')
        def generate(self, input_ids, attention_mask, **kwargs):
            answer = tokenizer(json.dumps(row['labels']), add_special_tokens=False)['input_ids']
            return torch.cat((input_ids, torch.tensor([answer] * len(input_ids))), dim=1)
    results = predict_batch(StubModel(), tokenizer, probe_rows)
    assert [p['prediction'] for p in results] == [row['labels']] * 2
    return {'weighted_loss_and_gradient_equivalence': 'passed',
            'weighted_accumulated_gradient_equivalence': 'passed',
            'actual_trainer_accumulation_equivalence': 'passed',
            'pinned_tokenizer_numeric_span_check': 'passed',
            'batched_left_padding_and_prompt_equivalence': 'passed',
            'batched_output_extraction_check': 'passed'}


if __name__ == '__main__':
    print(json.dumps(check()))
