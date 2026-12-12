"""Recalculate an actual 4B fine-tuning run against its own frozen baseline."""
import argparse
import hashlib
import json
from pathlib import Path

from .compare import align
from .optimize import VARIANTS, frozen_data
from .validation import gate, records_digest, summarize


def compare(folder, data, config):
    folder = Path(folder)
    base, training, rows, _ = frozen_data(data, config)
    receipt = json.loads((folder / 'b/receipt.json').read_text())
    ledger = json.loads((folder / 'experiment-ledger.json').read_text())
    history = json.loads((folder / 'b/validation-history.json').read_text())
    if (receipt['status'] != 'completed' or receipt['config'] != config
            or receipt['model'] != base['model'] or receipt['revision'] != base['revision']
            or receipt['variant_config'] != VARIANTS['b']
            or receipt['training_records_sha256'] != records_digest(training)
            or receipt['validation_records_sha256'] != records_digest(rows)
            or len(ledger['variants']) != 1 or ledger['variants'][0].get('exit_code') != 0
            or receipt['attempted_steps'] != 64 or receipt['scheduler_steps'] != 64):
        raise ValueError('Incomplete run or protocol mismatch')
    hashes, diagnostics = {}, {}

    def calculate(name):
        path = folder / 'b' / name
        values = align(rows, json.loads(path.read_text()))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        diagnostics[name] = {
            'identical_four_trait_scores': sum(
                v['prediction'] is not None and len(set(v['prediction'].values())) == 1
                for v in values),
            'records': len(values),
            'scope': 'Post-hoc diagnostic; not a pre-registered checkpoint gate',
        }
        return summarize(rows, [v['prediction'] for v in values])

    baseline = calculate('unadapted-validation-0-predictions.json')
    constant = json.loads((folder / 'b/constant-validation.json').read_text())
    import statistics
    median_scores = {c: statistics.median(r['labels'][c] for r in training) for c in ('TR', 'CC', 'LR', 'GRA')}
    if median_scores != constant['scores']:
        raise ValueError('The median was not calculated from the frozen training data')
    median = summarize(rows, [median_scores] * len(rows))
    if baseline != receipt['unadapted_validation'] or median != receipt['median_validation']:
        raise ValueError('Baseline metrics differ from actual predictions')
    checkpoints = []
    for entry in history:
        metrics = calculate(f'generated-validation-{entry["step"]}-predictions.json')
        quality = gate(metrics, baseline, median)
        if metrics != entry['metrics'] or quality != entry['quality_gate']:
            raise ValueError('Checkpoint metrics/gates differ from actual predictions')
        checkpoints.append({'step': entry['step'], 'metrics': metrics, 'quality_gate': quality,
            'collapse_alarm': entry['collapse_alarm'],
            'improvement_vs_unadapted_mae': baseline['selection_mae'] - metrics['selection_mae']})
    best = receipt['best']
    selected = next(c for c in checkpoints if c['step'] == best['step']) if best else None
    return {'scope': 'Repeated validation-set model selection against Writing9 labels, not examiner accuracy',
        'model': base['model'], 'revision': base['revision'], 'config': config,
        'records': len(rows), 'families': len({r['family'] for r in rows}),
        'training_records_sha256': records_digest(training), 'validation_records_sha256': records_digest(rows),
        'unadapted': baseline, 'training_median': median, 'median_scores': median_scores,
        'checkpoints': checkpoints, 'selected': selected,
        'passing_candidate': bool(selected and selected['quality_gate']['passed']),
        'attempted_steps': receipt['attempted_steps'], 'scheduler_steps': receipt['scheduler_steps'],
        'wandb_url': receipt['wandb_url'], 'compute': receipt['compute'],
        'training_metrics': receipt['training'], 'stopping': receipt['stopping'],
        'prediction_files_sha256': hashes, 'cross_trait_diagnostics': diagnostics,
        'test_used_for_selection': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', default='ms3/finetune-4b.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = compare(args.runs, args.data, json.loads(Path(args.config).read_text()))
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passing_candidate': result['passing_candidate'],
                     'mae': {c['step']: c['metrics']['selection_mae'] for c in result['checkpoints']}}))


if __name__ == '__main__':
    main()
