"""Run the actual generation-validation callback through Trainer and real offline W&B."""
import ast
from functools import partial
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace


def check():
    import torch
    import wandb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig, TrainerCallback, TrainingArguments
    from .experiment_tracking import record_validation, record_final
    from .optimization_loss import collate, trainer_class
    from .validation import CollapseMonitor, gate, summarize
    torch.set_num_threads(2)
    torch.manual_seed(215)
    config = Qwen3_5TextConfig(vocab_size=97, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, layer_types=['linear_attention', 'full_attention'],
        max_position_embeddings=128, pad_token_id=0, eos_token_id=2)
    model = get_peft_model(Qwen3_5ForCausalLM(config), LoraConfig(r=2, lora_alpha=4,
        target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    model.config.use_cache = False
    base = json.loads(Path('ms3/config-subset.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(base['model'], revision=base['revision'])
    rows = [dict(id=str(i), family=str(i//2), labels=dict(TR=i+4, CC=i+4, LR=i+4, GRA=i+4)) for i in range(6)]
    good = summarize(rows, [r['labels'] for r in rows])
    collapsed = summarize(rows, [dict(TR=4, CC=4, LR=4, GRA=4)] * len(rows))
    bad = summarize(rows, [dict(TR=0, CC=0, LR=0, GRA=0)] * len(rows))
    source = ast.parse(Path('ms3/optimize.py').read_text())
    callback = next(n for n in ast.walk(source) if isinstance(n, ast.ClassDef) and n.name == 'GenerationValidation')
    features = []
    for _ in range(4):
        ids = torch.randint(3, 97, (12,)).tolist()
        features.append(dict(input_ids=ids, attention_mask=[1]*12,
                             labels=[-100]*7+ids[7:], score_weights=[0.]*7+[1.,5.,1.,5.,1.]))
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)
        run = wandb.init(project='stepwise-ms3-offline-check', mode='offline', dir=directory,
                         job_type='actual-callback-smoke')
        best, history, stopping = {'step': None, 'selection_mae': float('inf')}, [], {'reason': None}
        def generated(label, step):
            assert not model.training
            return good if step == 1 else collapsed
        ns = dict(TrainerCallback=TrainerCallback, generated=generated, model=model, tokenizer=tokenizer,
            run=run, monitor=CollapseMonitor(), gate=gate, unadapted=bad, constant=bad, history=history,
            best=best, stopping=stopping, output=output, json=json, record_validation=record_validation,
            args=SimpleNamespace(variant='cpu-check'))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[callback], type_ignores=[])),
                     'ms3/optimize.py', 'exec'), ns)
        try:
            trainer = trainer_class()(model=model, args=TrainingArguments(output_dir=str(output/'trainer'),
                max_steps=4, per_device_train_batch_size=1, gradient_accumulation_steps=2,
                eval_strategy='steps', eval_steps=1, per_device_eval_batch_size=1,
                use_cpu=True, report_to=['wandb'], save_strategy='no', disable_tqdm=True,
                remove_unused_columns=False, dataloader_pin_memory=False),
                train_dataset=features, eval_dataset=features[:2],
                data_collator=partial(collate, pad_token_id=0), callbacks=[ns['GenerationValidation']()])
            trainer.train()
            assert trainer.state.global_step == 3
            assert best['step'] == 1 and best['quality_gate']['passed']
            assert len(history) == 3 and history[-1]['collapse_alarm']
            assert stopping['reason'] == 'consecutive_nearly_constant_predictions'
            assert (output/'best-adapter'/'adapter_model.safetensors').is_file()
            record_final(run, best, stopping, [1])
            assert run.summary['best_step'] == 1
        finally:
            run.finish()
    return {'actual_trainer_callback_and_offline_wandb': 'passed',
            'best_adapter_saved_before_collapse': 'passed', 'consecutive_collapse_early_stop': 'passed'}


if __name__ == '__main__':
    print(json.dumps(check()))
