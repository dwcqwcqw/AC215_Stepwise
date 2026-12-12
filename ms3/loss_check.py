"""Validate selected-position loss and accumulated gradients against full Qwen logits."""
import copy


def check():
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from .completion_loss import completion_loss

    torch.manual_seed(215)
    config = Qwen3_5TextConfig(vocab_size=97, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=['linear_attention', 'full_attention'],
        max_position_embeddings=128, pad_token_id=0, eos_token_id=2)
    reference = Qwen3_5ForCausalLM(config).eval()
    selected = copy.deepcopy(reference)
    ids = torch.randint(3, 97, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    labels = torch.full_like(ids, -100)
    labels[0, 7:] = ids[0, 7:]
    labels[1, 4:9] = ids[1, 4:9]
    inputs = {'input_ids': ids, 'attention_mask': mask, 'labels': labels}
    full_loss = reference(**inputs, use_cache=False).loss
    full_loss.backward()
    loss, outputs = completion_loss(selected, inputs, return_outputs=True)
    assert outputs.logits.shape[1] < ids.shape[1]
    torch.testing.assert_close(loss, full_loss, rtol=1e-5, atol=1e-6)
    loss.backward()

    def compare_gradients():
        for (name, expected), (_, actual) in zip(reference.named_parameters(), selected.named_parameters()):
            if expected.grad is None:
                assert actual.grad is None, name
            else:
                torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-4, atol=2e-6, msg=name)
    compare_gradients()
    selected.zero_grad(set_to_none=True)
    denominator = (labels[:, 1:] != -100).sum()
    for row in range(2):
        completion_loss(selected, {k: v[row:row + 1] for k, v in inputs.items()},
                        num_items_in_batch=denominator).backward()
    compare_gradients()
    selected.zero_grad(set_to_none=True)
    selected.train()
    selected.config.use_cache = False
    selected.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    checkpoint_loss = completion_loss(selected, inputs)
    torch.testing.assert_close(checkpoint_loss, full_loss, rtol=1e-5, atol=1e-6)
    checkpoint_loss.backward()
    compare_gradients()
    return {'completion_loss_equivalence': 'passed', 'accumulated_gradient_equivalence': 'passed',
            'checkpointed_gradient_equivalence': 'passed'}


if __name__ == '__main__':
    print(check())
