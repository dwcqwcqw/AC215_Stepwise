"""Bounded, validation-only MS3 ablations. Historical train.py stays reproducible."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from .data import CRITERIA
from .train import read_rows, predict
from .subset import select
from .validation import CollapseMonitor, baseline_screen, gate, records_digest, summarize, wandb_metrics
from .generation import predict_batch
from .experiment_tracking import record_probe, record_validation, record_final


VARIANTS = {
    'a': {'target_modules': ['q_proj', 'v_proj'], 'score_weight': 1},
    'b': {'target_modules': 'all-linear', 'score_weight': 1},
    'c': {'target_modules': 'all-linear', 'score_weight': 5},
}


def frozen_data(folder, config):
    folder = Path(folder)
    base = json.loads(Path(config['base_config']).read_text())
    for split, key in [('train', 'expected_training_sha256'), ('test', 'expected_test_sha256')]:
        if hashlib.sha256((folder / (split + '.jsonl')).read_bytes()).hexdigest() != base[key]:
            raise ValueError('Frozen ' + split + ' fingerprint differs')
    rows, coverage = select(read_rows(folder / 'train.jsonl', 100000), config['train_limit'],
                            config['seed'], minimum_per_band=8)
    validation = read_rows(folder / 'validation.jsonl', config['validation_limit'])
    if records_digest(rows) != config['training_records_sha256']:
        raise ValueError('Pilot training records differ')
    if records_digest(validation) != config['validation_records_sha256']:
        raise ValueError('Validation records differ')
    if {r['family'] for r in rows} & {r['family'] for r in validation}:
        raise ValueError('Training/validation family overlap')
    return base, rows, validation, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default='ms3/optimization.json')
    parser.add_argument('--variant', choices=VARIANTS, required=True)
    args = parser.parse_args()
    import torch
    import wandb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, TrainingArguments, TrainerCallback, set_seed
    from .optimization_loss import encode, collate, trainer_class

    config = json.loads(Path(args.config).read_text())
    base, rows, validation, coverage = frozen_data(args.data, config)
    variant = VARIANTS[args.variant]
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This controlled experiment requires a BF16-capable CUDA device')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    set_seed(config['seed'])
    run = wandb.init(project=base['wandb_project'], name=os.environ['MS3_RUN_NAME'] + '-' + args.variant,
                     group=config['experiment_group'], job_type='validation-ablation',
                     config={**config, **variant, 'variant': args.variant,
                             'precision': 'bf16', 'model': base['model'], 'revision': base['revision']})
    run.define_metric('generated_validation/*', step_metric='train/global_step')
    tokenizer = AutoTokenizer.from_pretrained(base['model'], revision=base['revision'])
    tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3_5ForCausalLM.from_pretrained(base['model'], revision=base['revision'],
                                             torch_dtype=torch.bfloat16).to('cuda')
    history, best, stopping = [], {'selection_mae': float('inf'), 'step': None}, {'reason': None}

    def generated(label, step):
        was_training = model.training
        model.eval()
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                predictions = []
                size = config['generation_batch_size']
                for start in range(0, len(validation), size):
                    batch = validation[start:start + size]
                    values = predict_batch(model, tokenizer, batch, base['max_length'])
                    predictions.extend({'id': row['id'], 'reference': row['labels'], **value}
                                       for row, value in zip(batch, values))
                    index = start + len(batch)
                    if index % 32 == 0:
                        print(json.dumps({'event': 'validation_progress', 'variant': args.variant,
                            'phase': label, 'step': step, 'completed': index, 'total': len(validation)}), flush=True)
            metrics = summarize(validation, [p['prediction'] for p in predictions])
            (output / f'{label}-{step}-predictions.json').write_text(json.dumps(predictions, indent=2))
            (output / f'{label}-{step}-metrics.json').write_text(json.dumps(metrics, indent=2))
            return metrics
        finally:
            model.train(was_training)

    try:
        model.eval()
        probe_rows = validation[:config['generation_batch_size']]
        serial = [predict(model, tokenizer, r, base['max_length']) for r in probe_rows]
        batched = predict_batch(model, tokenizer, probe_rows, base['max_length'])
        probe = {'records': len(probe_rows),
            'identical_score_objects': sum(a['prediction'] == b['prediction'] for a, b in zip(serial, batched)),
            'serial_scores': [p['prediction'] for p in serial],
            'batched_scores': [p['prediction'] for p in batched],
            'scope': 'BF16 batched logits may change close argmax decisions; all A/B/C use the same batch protocol.'}
        (output / 'generation-batch-probe.json').write_text(json.dumps(probe, indent=2))
        record_probe(run, config, probe)
        print(json.dumps({'event': 'generation_batch_probe', 'variant': args.variant, **probe}), flush=True)
        unadapted = generated('unadapted-validation', 0)
        median = {c: statistics.median(r['labels'][c] for r in rows) for c in CRITERIA}
        constant = summarize(validation, [median] * len(validation))
        (output / 'constant-validation.json').write_text(json.dumps({'scores': median, 'metrics': constant}, indent=2))
        run.log({'train/global_step': 0, **wandb_metrics(unadapted, 'unadapted_validation'),
                 **wandb_metrics(constant, 'median_validation')})
        # Optional cost screen for a newly evaluated model. This is not a quality claim.
        margin = config.get('baseline_screen_margin')
        if margin is not None:
            reasons = baseline_screen(unadapted, constant, margin)
            run.summary.update({'baseline_screen_passed': not reasons,
                                'baseline_screen_reasons': reasons})
            if reasons:
                receipt = {'status': 'baseline_only_budget_screen', 'variant': args.variant,
                    'config': config, 'variant_config': variant,
                    'model': base['model'], 'revision': base['revision'],
                    'training_records_sha256': records_digest(rows),
                    'validation_records_sha256': records_digest(validation),
                    'unadapted_validation': unadapted, 'median_validation': constant,
                    'screen_reasons': reasons, 'training_started': False,
                    'wandb_url': run.url, 'test_split_used_for_generation': False}
                (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False))
                print(json.dumps({'event': 'baseline_screen_stopped', 'variant': args.variant,
                                  'reasons': reasons, 'wandb_url': run.url}), flush=True)
                return
        # Keep initialization independent of the preceding validation computation.
        set_seed(config['seed'])
        model = get_peft_model(model, LoraConfig(r=config['lora_r'], lora_alpha=config['lora_alpha'],
            lora_dropout=.05, target_modules=variant['target_modules'], task_type='CAUSAL_LM'))
        model.config.use_cache = False
        adapter_names = [n for n, m in model.named_modules() if hasattr(m, 'lora_A')]
        blocks = sorted({int(n.split('.layers.')[1].split('.')[0]) for n in adapter_names if '.layers.' in n})
        parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        (output / 'adapter-coverage.json').write_text(json.dumps(
            {'blocks': blocks, 'modules': adapter_names, 'trainable_parameters': parameters}, indent=2))
        if len(blocks) != config.get('expected_adapted_layers', 6 if args.variant == 'a' else 24):
            raise RuntimeError('Unexpected adapter coverage')
        encoded = [encode(tokenizer, r, base['max_length'], variant['score_weight']) for r in rows]
        encoded_validation = [encode(tokenizer, r, base['max_length'], variant['score_weight']) for r in validation]
        monitor = CollapseMonitor()

        class GenerationValidation(TrainerCallback):
            def on_evaluate(self, training_args, state, control, **kwargs):
                metrics = generated('generated-validation', state.global_step)
                collapse = monitor.observe(metrics)
                quality = gate(metrics, unadapted, constant)
                entry = {'step': state.global_step, 'metrics': metrics, 'quality_gate': quality,
                         'collapse_streaks': dict(monitor.streaks), 'collapse_alarm': collapse}
                history.append(entry)
                # A collapsed checkpoint cannot be chosen even if its aggregate MAE looks lower.
                eligible = metrics['completion_rate'] == 1 and all(
                    v['dominant_fraction_valid'] < .95 for v in metrics['prediction_distribution'].values())
                rank = (not quality['passed'], metrics['selection_mae'])
                previous_rank = (not best.get('quality_gate', {}).get('passed', False), best['selection_mae'])
                if eligible and rank < previous_rank:
                    best.update(selection_mae=metrics['selection_mae'], step=state.global_step,
                                metrics=metrics, quality_gate=quality)
                    model.save_pretrained(output / 'best-adapter')
                    tokenizer.save_pretrained(output / 'best-adapter')
                (output / 'validation-history.json').write_text(json.dumps(history, indent=2))
                record_validation(run, state.global_step, metrics, quality, collapse)
                print(json.dumps({'event': 'generated_validation', 'variant': args.variant,
                    'step': state.global_step, 'selection_mae': metrics['selection_mae'],
                    'distribution': metrics['prediction_distribution'], 'quality_gate': quality,
                    'collapse_alarm': collapse}), flush=True)
                if collapse:
                    stopping['reason'] = 'consecutive_nearly_constant_predictions'
                    control.should_training_stop = True

        started = time.monotonic()
        trainer = trainer_class()(model=model, args=TrainingArguments(
            output_dir=str(output / 'checkpoints'), num_train_epochs=1,
            learning_rate=config['learning_rate'], warmup_ratio=config['warmup_ratio'],
            per_device_train_batch_size=config.get('microbatch_size', 4), per_device_eval_batch_size=1,
            gradient_accumulation_steps=config.get('gradient_accumulation_steps', 2),
            eval_strategy='steps', eval_steps=config['eval_steps'],
            save_strategy='no', logging_steps=4, bf16=True, fp16=False,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
            remove_unused_columns=False, report_to=['wandb'], seed=config['seed'], data_seed=config['seed'],
            dataloader_num_workers=0), train_dataset=encoded, eval_dataset=encoded_validation,
            data_collator=partial(collate, pad_token_id=tokenizer.pad_token_id),
            callbacks=[GenerationValidation()])
        train_result = trainer.train()
        if not history or history[-1]['step'] != trainer.state.global_step:
            trainer.evaluate()
        receipt = {'status': 'completed', 'variant': args.variant, 'config': config, 'variant_config': variant,
            'model': base['model'], 'revision': base['revision'],
            'training_coverage': coverage, 'training_records_sha256': records_digest(rows),
            'validation_records_sha256': records_digest(validation),
            'unadapted_validation': unadapted, 'median_validation': constant,
            'best': best if best['step'] is not None else None, 'stopping': stopping,
            'attempted_steps': trainer.state.global_step,
            'scheduler_steps': trainer.lr_scheduler.state_dict().get('last_epoch'),
            'training': train_result.metrics, 'elapsed_train_and_validation_seconds': time.monotonic() - started,
            'wandb_run_id': run.id, 'wandb_url': run.url,
            'compute': {'device': torch.cuda.get_device_name(0), 'precision': 'bf16',
                        'peak_memory_bytes': torch.cuda.max_memory_allocated()},
            'test_split_used_for_generation': False,
            'selection_scope': 'Validation-only exploratory pilot; not final test or examiner accuracy.'}
        (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False))
        record_final(run, best, stopping, blocks)
        print(json.dumps({'event': 'variant_completed', 'variant': args.variant,
                         'best_step': best['step'], 'quality_gate': best.get('quality_gate'),
                         'wandb_url': run.url}), flush=True)
    finally:
        import sys
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    main()
