"""MS3 fine-tuning: LoRA on a Qwen model with a four-output regression head (TR, CC, LR, GRA).

Runs the same way locally (CPU smoke test) and as a Vertex AI custom job (GPU).
Inputs are the prompt-grouped splits written by services/essays; outputs are the
LoRA adapter, test predictions and a results file tied to the data and config versions.
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from pathlib import Path
import torch
import yaml
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from shared.common import digest, log, write_json
from shared.evaluation import CRITERIA, flatten, mean_baseline, metrics

PROMPT = ('IELTS Academic Writing Task 2. Score the essay on Task Response, Coherence and Cohesion, '
          'Lexical Resource, and Grammatical Range and Accuracy.\n\nQuestion:\n{question}\n\nEssay:\n{essay}')


def local_path(path) -> Path:
    """Vertex AI mounts Cloud Storage at /gcs, so gs://bucket/x is read and written as /gcs/bucket/x."""
    path = str(path)
    return Path('/gcs/' + path[5:]) if path.startswith('gs://') else Path(path)


def secret_from_secret_manager(name: str) -> str:
    """Read a Secret Manager secret with the job's own service account (no key file, no extra package)."""
    token_request = urllib.request.Request(
        'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token',
        headers={'Metadata-Flavor': 'Google'})
    with urllib.request.urlopen(token_request, timeout=10) as response: token = json.load(response)['access_token']
    request = urllib.request.Request(f'https://secretmanager.googleapis.com/v1/{name}:access',
                                     headers={'Authorization': f'Bearer {token}'})
    with urllib.request.urlopen(request, timeout=10) as response:
        return base64.b64decode(json.load(response)['payload']['data']).decode().strip()


def read_split(data_dir: Path, name: str, limit=None):
    # Split on \n only: essays may contain Unicode line separators that splitlines() would break on.
    rows = [json.loads(line) for line in (data_dir/f'{name}.jsonl').read_text(encoding='utf-8').split('\n') if line.strip()]
    return rows[:limit] if limit else rows


def label_scaling(rows):
    """Per-criterion mean and spread of the training labels. The head (no bias) learns standardised
    scores, so it does not have to climb from 0 to ~6.5 before learning differences between essays."""
    scaling = {}
    for c in CRITERIA:
        values = [float(r['scores'][c]) for r in rows]
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5 or 1.0
        scaling[c] = {'mean': mean, 'std': std}
    return scaling


def to_bands(outputs, scaling):
    return [{c: float(p[i]) * scaling[c]['std'] + scaling[c]['mean'] for i, c in enumerate(CRITERIA)} for p in outputs]


class Essays(Dataset):
    def __init__(self, rows, tokenizer, max_length, scaling):
        self.rows, self.tokenizer, self.max_length, self.scaling = rows, tokenizer, max_length, scaling

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        encoded = self.tokenizer(PROMPT.format(question=row['question'], essay=row['essay']),
                                 truncation=True, max_length=self.max_length)
        encoded['labels'] = [(float(row['scores'][c]) - self.scaling[c]['mean']) / self.scaling[c]['std'] for c in CRITERIA]
        return encoded


def load_model(cfg):
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    kwargs = {'num_labels': len(CRITERIA), 'problem_type': 'regression'}
    quantized = cuda and cfg.get('quantization') == '4bit'
    if quantized:
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', llm_int8_skip_modules=['score'],
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
    elif bf16:
        kwargs['torch_dtype'] = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(cfg['base_model'])
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(cfg['base_model'], **kwargs)
    model.config.pad_token_id = tokenizer.pad_token_id
    if quantized: model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.get('gradient_checkpointing', True))
    lora = cfg['lora']
    # SEQ_CLS keeps the new regression head ("score") fully trainable next to the LoRA weights.
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=lora['r'], lora_alpha=lora['alpha'],
                                             lora_dropout=lora['dropout'], target_modules=lora['target_modules']))
    return model, tokenizer, {'cuda': cuda, 'bf16': bf16, 'quantized': quantized,
                              'device': torch.cuda.get_device_name(0) if cuda else 'cpu'}


def summary_metrics_for(scaling):
    def summary_metrics(eval_pred):
        predictions, labels = eval_pred
        result = metrics(to_bands(predictions, scaling), to_bands(labels, scaling))
        return {'criterion_mae_mean': result['criterion_mae_mean'], 'overall_mae': result['overall']['mae'],
                'overall_within_0_5': result['overall']['within_0_5']}
    return summary_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-dir', default=os.getenv('MS3_DATA_DIR', '/data/ms3/processed'))
    parser.add_argument('--output-dir', default=os.getenv('AIP_MODEL_DIR', '/data/ms3/models'))
    args = parser.parse_args()
    config_text = Path(args.config).read_text()
    cfg = yaml.safe_load(config_text)
    config_sha = digest(config_text.encode())[:12]
    data_dir = local_path(args.data_dir)
    manifest = json.loads((data_dir/'manifest.json').read_text())
    if not manifest.get('training_approved'):
        log('ms3_data_not_approved', note='training_approved=false in data/ms3/sources.lock.json; results are provisional')
    set_seed(cfg.get('seed', 215))

    run_name = f"{cfg['name']}-{manifest['split_snapshot']}-{config_sha[:8]}-{time.strftime('%Y%m%d-%H%M%S')}"
    output_dir = local_path(args.output_dir)/run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    if os.getenv('WANDB_SECRET') and not os.getenv('WANDB_API_KEY'):
        os.environ['WANDB_API_KEY'] = secret_from_secret_manager(os.environ['WANDB_SECRET'])
    use_wandb = os.getenv('WANDB_MODE', 'disabled') != 'disabled' and (os.getenv('WANDB_API_KEY') or os.getenv('WANDB_MODE') == 'offline')
    run_config = {'config': cfg, 'config_sha': config_sha, 'data': {k: manifest[k] for k in
                  ('source_snapshot', 'split_snapshot', 'training_approved', 'rules')}, 'git_commit': os.getenv('GIT_COMMIT', '')}
    if use_wandb:
        import wandb
        wandb.init(project=cfg.get('wandb_project', 'stepwise-ms3'), entity=os.getenv('WANDB_ENTITY') or None,
                   name=run_name, config=run_config, tags=[cfg['name'], manifest['split_snapshot']])

    limits = cfg.get('limits', {})
    train_rows = read_split(data_dir, 'train', limits.get('train'))
    val_rows = read_split(data_dir, 'val', limits.get('eval'))
    test_rows = read_split(data_dir, 'test', limits.get('eval'))
    scaling = label_scaling(train_rows)
    model, tokenizer, hardware = load_model(cfg)
    log('training_started', run=run_name, base_model=cfg['base_model'], train=len(train_rows), val=len(val_rows),
        test=len(test_rows), **hardware, wandb=bool(use_wandb))

    t = cfg['training']
    training_args = TrainingArguments(
        output_dir=str(output_dir/'checkpoints'), run_name=run_name, seed=cfg.get('seed', 215),
        num_train_epochs=t.get('epochs', 1), max_steps=t.get('max_steps', -1),
        per_device_train_batch_size=t['batch_size'], per_device_eval_batch_size=t.get('eval_batch_size', t['batch_size']),
        gradient_accumulation_steps=t.get('gradient_accumulation', 1), learning_rate=t['learning_rate'],
        weight_decay=t.get('weight_decay', 0.0), warmup_ratio=t.get('warmup_ratio', 0.0),
        lr_scheduler_type=t.get('scheduler', 'linear'), logging_steps=t.get('logging_steps', 10),
        eval_strategy=t.get('eval_strategy', 'epoch'), save_strategy='no',
        bf16=hardware['bf16'], fp16=hardware['cuda'] and not hardware['bf16'],
        gradient_checkpointing=hardware['cuda'] and cfg.get('gradient_checkpointing', True),
        gradient_checkpointing_kwargs={'use_reentrant': False},
        report_to=['wandb'] if use_wandb else [], dataloader_num_workers=t.get('workers', 0))
    max_length = cfg.get('max_length', 1024)
    trainer = Trainer(model=model, args=training_args, processing_class=tokenizer,
                      train_dataset=Essays(train_rows, tokenizer, max_length, scaling),
                      eval_dataset=Essays(val_rows, tokenizer, max_length, scaling),
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=summary_metrics_for(scaling))
    started = time.monotonic()
    trainer.train()
    train_seconds = round(time.monotonic() - started, 1)

    def evaluate(rows, name):
        return to_bands(trainer.predict(Essays(rows, tokenizer, max_length, scaling)).predictions, scaling)

    test_predictions = evaluate(test_rows, 'test')
    targets = [r['scores'] for r in test_rows]
    results = {
        'run': run_name, **run_config, 'hardware': hardware, 'train_seconds': train_seconds, 'label_scaling': scaling,
        'rows': {'train': len(train_rows), 'val': len(val_rows), 'test': len(test_rows)},
        'test': {'model': metrics(test_predictions, targets),
                 'train_mean_baseline': metrics(mean_baseline([r['scores'] for r in train_rows], len(test_rows)), targets)},
        'val': {'model': metrics(evaluate(val_rows, 'val'), [r['scores'] for r in val_rows])},
    }
    trainer.model.save_pretrained(output_dir/'adapter')
    tokenizer.save_pretrained(output_dir/'adapter')
    write_json(output_dir/'adapter'/'label_scaling.json', scaling)   # the scorer needs it to turn outputs into bands
    (output_dir/'test_predictions.jsonl').write_text(''.join(json.dumps(
        {'essay_id': r['essay_id'], 'prediction': p, 'target': r['scores']}) + '\n' for r, p in zip(test_rows, test_predictions)))
    write_json(output_dir/'results.json', results)
    log('training_complete', run=run_name, output=str(output_dir), train_seconds=train_seconds,
        test_criterion_mae=round(results['test']['model']['criterion_mae_mean'], 4),
        test_overall_within_0_5=round(results['test']['model']['overall']['within_0_5'], 4),
        baseline_criterion_mae=round(results['test']['train_mean_baseline']['criterion_mae_mean'], 4))
    if use_wandb:
        import wandb
        wandb.summary.update({**flatten(results['test']['model'], 'test/'),
                              **flatten(results['test']['train_mean_baseline'], 'baseline/'), 'train_seconds': train_seconds})
        artifact = wandb.Artifact(f"{cfg['name']}-adapter", type='model', metadata={'run': run_name, **run_config['data']})
        artifact.add_dir(str(output_dir/'adapter'))
        artifact.add_file(str(output_dir/'results.json'))
        wandb.log_artifact(artifact)
        wandb.finish()


if __name__ == '__main__': main()
