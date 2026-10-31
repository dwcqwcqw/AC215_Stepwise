"""Check the pinned tokenizer contract in the built training environment, without GPU."""
import json
from pathlib import Path

from transformers import AutoTokenizer

from .train import messages


def main():
    config = json.loads(Path('ms3/config.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'])
    inputs = tokenizer.apply_chat_template(
        messages({'prompt': 'Should students study science?', 'essay': 'Science develops useful skills.'}),
        add_generation_prompt=True, enable_thinking=False, return_tensors='pt', return_dict=True)
    assert inputs['input_ids'].ndim == 2 and inputs['input_ids'].shape[0] == 1
    assert inputs['input_ids'].shape == inputs['attention_mask'].shape
    assert inputs['input_ids'].shape[1] + 64 < config['max_length']
    print(json.dumps({'tokenizer_contract': 'passed', 'input_tokens': inputs['input_ids'].shape[1]}))
    from .loss_check import check
    print(json.dumps(check()))


if __name__ == '__main__':
    main()
