"""One bounded, criterion-conditioned pilot with a real 16-essay fit gate."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import time

from .data import CRITERIA
from .criterion_scoring import PROMPT_VERSION, encode, predict, diagnostics
from .optimize import frozen_data
from .optimization_loss import collate, completion_loss
from .subset import select
from .validation import records_digest, summarize, gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    import torch
    import wandb
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, set_seed

    config = json.loads(Path(args.config).read_text())
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This bounded cloud pilot requires BF16 CUDA')
    set_seed(config['seed'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    base_config, pool, old_validation, _ = frozen_data(args.data, config)
    # frozen_data uses the 512-row reference pool; the pilot is an explicit subset.
    training, coverage = select(pool, config['pilot_training_essays'], config['seed'], minimum_per_band=1)
    validation, _ = select(old_validation, config['pilot_validation_essays'], config['seed'], minimum_per_band=1)
    candidates = sorted(training, key=lambda r: (len(r['essay']), hashlib.sha256(r['id'].encode()).hexdigest()))
    sanity, vectors = [], set()
    for row in candidates:
        vector = tuple(row['labels'][c] for c in CRITERIA)
        if vector not in vectors:
            sanity.append(row)
            vectors.add(vector)
        if len(sanity) == 16:
            break
    if len(sanity) != 16:
        raise ValueError('Need 16 training essays with distinct label vectors')
    data_receipt = {'training_essays': len(training), 'training_condition_rows': len(training) * 4,
        'validation_essays': len(validation), 'sanity_essays': len(sanity),
        'training_sha256': records_digest(training), 'validation_sha256': records_digest(validation),
        'sanity_sha256': records_digest(sanity), 'coverage': coverage,
        'human_labels_acquired': False, 'label_scope': 'Unverified site-label diagnostic only'}
    (output / 'data-receipt.json').write_text(json.dumps(data_receipt, indent=2))
    run = wandb.init(project='stepwise-ms3', group=config['experiment_group'],
        name=config['run_name'], job_type='criterion-conditioned-pilot',
        config={**config, 'prompt_version': PROMPT_VERSION, 'data': data_receipt})
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_config['model'], revision=base_config['revision'])
        tokenizer.pad_token = tokenizer.eos_token
        model = Qwen3_5ForCausalLM.from_pretrained(base_config['model'], revision=base_config['revision'],
            torch_dtype=torch.bfloat16, attn_implementation='eager').to('cuda')
        model.config.use_cache = False
        import statistics
        medians = {c: statistics.median(r['labels'][c] for r in training) for c in CRITERIA}
        median = summarize(validation, [medians] * len(validation))
        history = []

        def evaluate(phase, step, rows):
            predictions = predict(model, tokenizer, rows, batch_size=1, max_length=config['max_length'])
            metrics = summarize(rows, [p['prediction'] for p in predictions])
            diagnostic = diagnostics(rows, [p['prediction'] for p in predictions])
            (output / f'{phase}-{step}-predictions.json').write_text(json.dumps(predictions, indent=2))
            (output / f'{phase}-{step}-metrics.json').write_text(json.dumps(metrics, indent=2))
            log = {f'{phase}/step': step, f'{phase}/mae': metrics['selection_mae'],
                f'{phase}/completion_rate': metrics['completion_rate'],
                f'{phase}/equal_four_traits': diagnostic['identical_four_trait_predictions']}
            log.update({f'{phase}/{c}/mae': metrics['by_criterion'][c]['mae'] for c in CRITERIA})
            run.log(log)
            print(json.dumps({'event': 'criterion_evaluation', 'phase': phase,
                'step': step, 'mae': metrics['selection_mae'], 'diagnostics': diagnostic}), flush=True)
            return metrics, diagnostic

        unadapted, _ = evaluate('unadapted', 0, validation)
        run.summary['unadapted_mae'] = unadapted['selection_mae']
        run.summary['median_mae'] = median['selection_mae']

        def train(rows, phase, steps, lr, rank, modules, every, callback):
            nonlocal model
            model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2*rank,
                lora_dropout=0., target_modules=modules, task_type='CAUSAL_LM'))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            encoded = [encode(tokenizer, r, c, config['max_length']) for r in rows for c in CRITERIA]
            parameters = [p for p in model.parameters() if p.requires_grad]
            names = [n for n,p in model.named_parameters() if p.requires_grad]
            before = {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            optimizer = torch.optim.AdamW(parameters, lr=lr)
            rng = random.Random(config['seed'])
            order, cursor = [], 0
            losses, update_checked = [], False
            for step in range(1, steps + 1):
                if time.monotonic() - started > config['training_deadline_seconds']:
                    raise TimeoutError('Registered experiment deadline reached')
                model.train()
                optimizer.zero_grad(set_to_none=True)
                feature_groups = []
                for _ in range(4):
                    features = []
                    for _ in range(2):
                        if cursor >= len(order):
                            order = list(range(len(encoded)))
                            rng.shuffle(order)
                            cursor = 0
                        features.append(encoded[order[cursor]])
                        cursor += 1
                    feature_groups.append(collate(features, tokenizer.pad_token_id))
                denominator = sum((b['labels'][:,1:] != -100).sum().item() for b in feature_groups)
                accumulated = 0.
                for batch in feature_groups:
                    batch = {k:v.to('cuda') for k,v in batch.items()}
                    loss = completion_loss(model, batch, num_items_in_batch=denominator)
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite criterion loss')
                    loss.backward()
                    accumulated += float(loss.detach().cpu())
                gradients = [p.grad for p in parameters if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise ValueError('Missing or nonfinite criterion gradients')
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                optimizer.step()
                if not update_checked:
                    changed = sum(not torch.equal(before[n],p.detach().cpu())
                        for n,p in model.named_parameters() if p.requires_grad)
                    if not changed:
                        raise ValueError('Optimizer did not change adapter weights')
                    update_checked = True
                    (output / f'{phase}-parameter-check.json').write_text(json.dumps({
                        'changed_trainable_tensors':changed, 'trainable_names':names,
                        'trainable_parameters':sum(p.numel() for p in parameters)},indent=2))
                    before.clear()
                losses.append(accumulated)
                if step % 4 == 0:
                    run.log({f'{phase}/step':step, f'{phase}/loss':accumulated})
                    print(json.dumps({'event':'criterion_training','phase':phase,
                        'step':step,'loss':accumulated}),flush=True)
                if step % every == 0 or step == steps:
                    if callback(step):
                        return {'steps':step,'losses':losses,'stopped_by_callback':True}
            return {'steps':steps,'losses':losses,'stopped_by_callback':False}

        sanity_passed = False
        def sanity_check(step):
            nonlocal sanity_passed
            metrics, _ = evaluate('sanity', step, sanity)
            predictions = json.loads((output/f'sanity-{step}-predictions.json').read_text())
            fitted = sum(p['prediction'] is not None and all(
                abs(p['prediction'][c]-p['reference'][c]) <= .5 for c in CRITERIA) for p in predictions)
            sanity_passed = fitted >= 14
            run.log({'sanity/step':step,'sanity/fitted_essays':fitted})
            return sanity_passed
        sanity_training = train(sanity, 'sanity', config['sanity_max_steps'],
            3e-4, 16, 'all-linear', 32, sanity_check)
        if not sanity_passed:
            receipt = {'status':'sanity_failed_no_expansion','sanity_training':sanity_training,
                'unadapted':unadapted,'median':median,'data':data_receipt,'wandb_url':run.url}
        else:
            # Sanity adaptation must not initialize the scored experiment.
            model = model.unload()
            if any(hasattr(module,'lora_A') for module in model.modules()):
                raise ValueError('Sanity adapter was not fully removed')
            if hasattr(model,'peft_config'):
                delattr(model,'peft_config')
            gc.collect()
            torch.cuda.empty_cache()
            best = None
            collapse_streak = 0
            def checkpoint(step):
                nonlocal best, collapse_streak
                metrics, diagnostic = evaluate('validation', step, validation)
                quality = gate(metrics, unadapted, median)
                cross_alarm = (diagnostic['reference_identical_four_traits']/len(validation) < .2
                    and diagnostic['identical_four_trait_predictions']/len(validation) > .8)
                single_alarm = any(v['dominant_fraction_valid'] >= .95
                    for v in metrics['prediction_distribution'].values())
                collapse_streak = collapse_streak + 1 if cross_alarm or single_alarm else 0
                entry = {'step':step,'metrics':metrics,'diagnostics':diagnostic,
                    'quality_gate':quality,'cross_trait_alarm':cross_alarm}
                history.append(entry)
                if not cross_alarm and not single_alarm and metrics['completion_rate']==1 and (
                    best is None or metrics['selection_mae'] < best['metrics']['selection_mae']):
                    best = entry
                    model.save_pretrained(output/'best-adapter')
                    tokenizer.save_pretrained(output/'best-adapter')
                (output/'validation-history.json').write_text(json.dumps(history,indent=2))
                return collapse_streak >= 2
            main_training = train(training, 'main', config['main_max_steps'],
                5e-5, 8, ['q_proj','v_proj'], 16, checkpoint)
            receipt = {'status':'completed','sanity_training':sanity_training,
                'main_training':main_training,'unadapted':unadapted,'median':median,
                'best':best,'data':data_receipt,'wandb_url':run.url,
                'model':base_config['model'],'revision':base_config['revision'],
                'prompt_version':PROMPT_VERSION,'test_evaluated':False,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
        receipt.update(elapsed_seconds=time.monotonic()-started,
            scope='Small site-label development pilot; not a Gemini win or examiner accuracy')
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2))
        run.summary.update({'status':receipt['status'],'sanity_passed':sanity_passed,
            'elapsed_seconds':receipt['elapsed_seconds']})
    finally:
        import sys
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    main()
