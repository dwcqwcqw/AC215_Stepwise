"""Recalculate A/B/C agreement from actual predictions on the frozen validation set."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .compare import align
from .optimize import VARIANTS
from .train import read_rows
from .validation import gate, records_digest, summarize


def compare(folder, validation, config):
    folder = Path(folder)
    rows = read_rows(validation, config['validation_limit'])
    if records_digest(rows) != config['validation_records_sha256']:
        raise ValueError('Validation records differ from the registered protocol')
    variants, baseline_predictions, baselines, medians, hashes = {}, {}, {}, {}, {}

    def predictions(path):
        hashes[str(path.relative_to(folder))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return [r['prediction'] for r in align(rows, json.loads(path.read_text()))]

    for name, expected in VARIANTS.items():
        root = folder / name
        receipt = json.loads((root / 'receipt.json').read_text())
        history = json.loads((root / 'validation-history.json').read_text())
        coverage = json.loads((root / 'adapter-coverage.json').read_text())
        if (receipt['status'] != 'completed' or receipt['variant'] != name or receipt['variant_config'] != expected
                or receipt['training_records_sha256'] != config['training_records_sha256']
                or receipt['validation_records_sha256'] != config['validation_records_sha256']):
            raise ValueError('Missing, failed or mismatched variant: ' + name)
        for key in ('learning_rate', 'warmup_ratio', 'seed', 'train_limit', 'validation_limit',
                    'lora_r', 'lora_alpha', 'generation_batch_size', 'eval_steps'):
            if receipt['config'][key] != config[key]:
                raise ValueError('Uncontrolled configuration differs: ' + key)
        baseline_predictions[name] = predictions(root / 'unadapted-validation-0-predictions.json')
        baselines[name] = summarize(rows, baseline_predictions[name])
        constant = json.loads((root / 'constant-validation.json').read_text())
        medians[name] = summarize(rows, [constant['scores']] * len(rows))
        for event in history:
            actual = summarize(rows, predictions(root / f'generated-validation-{event["step"]}-predictions.json'))
            if not math.isclose(actual['selection_mae'], event['metrics']['selection_mae'], abs_tol=1e-12):
                raise ValueError('Recorded checkpoint MAE differs from its predictions')
        chosen = receipt['best'] or history[-1]
        actual = summarize(rows, predictions(root / f'generated-validation-{chosen["step"]}-predictions.json'))
        quality = gate(actual, baselines[name], medians[name])
        if quality != chosen['quality_gate']:
            raise ValueError('Recorded quality gate differs from recalculation')
        variants[name] = {'variant_config': expected, 'selected_step': chosen['step'],
            'selection_scope': 'best_noncollapsed_checkpoint' if receipt['best'] else 'last_checkpoint_no_eligible_adapter',
            'metrics': actual, 'quality_gate': quality, 'history': history,
            'adapted_decoder_layers': len(coverage['blocks']), 'trainable_parameters': coverage['trainable_parameters'],
            'attempted_steps': receipt['attempted_steps'], 'scheduler_steps': receipt['scheduler_steps'],
            'wandb_url': receipt['wandb_url'], 'unadapted_validation_mae': baselines[name]['selection_mae'],
            'median_validation_mae': medians[name]['selection_mae']}
    same_baseline = all(p == baseline_predictions['a'] for p in baseline_predictions.values())
    passed = [name for name, value in variants.items() if value['quality_gate']['passed']]
    winner = min(passed, key=lambda n: variants[n]['metrics']['selection_mae']) if passed and same_baseline else None
    return {'scope': 'Exploratory validation comparison, not final test or examiner accuracy',
        'validation_records': len(rows), 'families': len({r['family'] for r in rows}),
        'training_records_sha256': config['training_records_sha256'],
        'validation_records_sha256': config['validation_records_sha256'],
        'baseline_scores_identical_across_runs': same_baseline, 'baselines_by_variant': baselines,
        'median_baselines_by_variant': medians, 'variants': variants, 'passing_candidate': winner,
        'prediction_files_sha256': hashes,
        'limitations': ['One seed and 128 validation essays; this is model selection, not an untouched test.',
            'All variants share batch-8 BF16 generation. Serial inference can give different scores.',
            'C uses a weighted objective; its token loss is not directly comparable with A/B.',
            'Agreement is against third-party Writing9 labels, not verified examiner marks.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', required=True)
    parser.add_argument('--validation', required=True)
    parser.add_argument('--config', default='ms3/optimization.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = compare(args.runs, args.validation, json.loads(Path(args.config).read_text()))
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passing_candidate': report['passing_candidate'], 'mae': {
        name: v['metrics']['selection_mae'] for name, v in report['variants'].items()}}))


if __name__ == '__main__':
    main()
