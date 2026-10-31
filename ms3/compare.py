"""Compare actual predictions only after verifying the frozen test IDs and labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from .metrics import evaluate
from .train import read_rows


def align(records, predictions):
    by_id = {row['id']: row for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {r['id'] for r in records}:
        raise ValueError('Predictions must contain every selected ID exactly once')
    ordered = [by_id[r['id']] for r in records]
    if any(result['reference'] != row['labels'] for row, result in zip(records, ordered)):
        raise ValueError('Reference labels differ from the frozen test data')
    return ordered


def summarize(records, predictions):
    ordered = align(records, predictions)
    metrics = evaluate([r['labels'] for r in records], [r['prediction'] for r in ordered])
    families = defaultdict(list)
    for row, result in zip(records, ordered):
        families[row['family']].append((row['labels'], result['prediction']))
    family_metrics = [evaluate([r for r, _ in group], [p for _, p in group])
                      for group in families.values()]
    valid_families = [m for m in family_metrics if m['macro_mae_valid'] is not None]
    metrics['family_balanced'] = {
        'families': len(families), 'families_with_valid_predictions': len(valid_families),
        'macro_mae_valid': statistics.mean(m['macro_mae_valid'] for m in valid_families) if valid_families else None,
        'macro_within_half_band_all': statistics.mean(
            v['within_half_band_all'] for m in family_metrics for v in m['by_criterion'].values()),
        'definition': 'Equal weight per represented prompt/essay family; MAE conditions on valid predictions.'}
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', required=True)
    parser.add_argument('--qwen', required=True, help='Directory with actual unadapted/adapted prediction files')
    parser.add_argument('--gemini', required=True, help='Actual completed baseline prediction file')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    records = read_rows(args.test, 96)
    if len(records) != 96:
        raise ValueError('The formal comparison requires all 96 selected test records')
    selected_hash = hashlib.sha256('\n'.join(r['id'] for r in records).encode()).hexdigest()
    median = json.loads(Path('docs/ms3/training-median-baseline.json').read_text())
    if median['selected_id_sha256'] != selected_hash or median['test_pool_sha256'] != hashlib.sha256(Path(args.test).read_bytes()).hexdigest():
        raise ValueError('The test sample differs from the frozen median/Gemini benchmark')
    files = {'unadapted_qwen': Path(args.qwen) / 'unadapted-predictions.json',
             'adapted_qwen': Path(args.qwen) / 'adapted-predictions.json', 'gemini_rag': Path(args.gemini)}
    report = {'test_pool_sha256': median['test_pool_sha256'], 'selected_id_sha256': selected_hash,
        'records': 96, 'families': len({r['family'] for r in records}),
        'largest_family_records': max(Counter(r['family'] for r in records).values()),
        'models': {}, 'prediction_file_sha256': {},
        'limitation': 'Third-party label agreement, not examiner accuracy. Unequal topic coverage limits generalization.'}
    for model, path in files.items():
        predictions = json.loads(path.read_text())
        report['models'][model] = summarize(records, predictions)
        report['prediction_file_sha256'][model] = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = [{'id': r['id'], 'reference': r['labels'], 'prediction': median['constant_prediction']} for r in records]
    report['models']['training_median'] = summarize(records, reference)
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({name: m['macro_mae_valid'] for name, m in report['models'].items()}))


if __name__ == '__main__':
    main()
