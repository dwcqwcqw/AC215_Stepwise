"""Generation-based validation and explicit gates; never reads the test split."""
from collections import Counter, defaultdict
import hashlib
import json
import statistics

from .data import CRITERIA
from .metrics import evaluate


def records_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def summarize(rows, predictions):
    metrics = evaluate([r['labels'] for r in rows], predictions)
    valid = [isinstance(p, dict) and evaluate([r['labels']], [p])['valid'] == 1
             for r, p in zip(rows, predictions)]
    metrics['selection_mae'] = sum(
        sum(abs(p[c] - r['labels'][c]) for c in CRITERIA) / 4 if ok else 9
        for r, p, ok in zip(rows, predictions, valid)) / len(rows)
    distributions, errors, families = {}, {}, defaultdict(list)
    for c in CRITERIA:
        counts = Counter(p[c] for p, ok in zip(predictions, valid) if ok)
        mode, count = counts.most_common(1)[0] if counts else (None, 0)
        distributions[c] = {'counts': {str(k): v for k, v in sorted(counts.items())},
            'unique': len(counts), 'mode': mode,
            'dominant_fraction_valid': count / metrics['valid'] if metrics['valid'] else 1}
        bands = defaultdict(list)
        for r, p, ok in zip(rows, predictions, valid):
            bands[r['labels'][c]].append(abs(p[c] - r['labels'][c]) if ok else 9)
        errors[c] = {str(k): {'n': len(v), 'mae_with_invalid_penalty': statistics.mean(v)}
                     for k, v in sorted(bands.items())}
    for r, p, ok in zip(rows, predictions, valid):
        families[r['family']].append(sum(abs(p[c] - r['labels'][c]) for c in CRITERIA) / 4 if ok else 9)
    metrics.update(prediction_distribution=distributions, by_reference_band=errors,
                   equal_family_mae=statistics.mean(statistics.mean(v) for v in families.values()),
                   invalid_penalty_band_points=9)
    return metrics


def gate(metrics, unadapted, median, maximum_regression=.1):
    reasons = []
    if metrics['completion_rate'] < 1:
        reasons.append('invalid_outputs')
    if any(v['dominant_fraction_valid'] >= .95 for v in metrics['prediction_distribution'].values()):
        reasons.append('nearly_constant_dimension')
    if metrics['selection_mae'] >= min(unadapted['selection_mae'], median['selection_mae']):
        reasons.append('does_not_beat_both_baselines')
    for c in CRITERIA:
        current = metrics['by_criterion'][c]['mae']
        previous = unadapted['by_criterion'][c]['mae']
        if current is None or previous is None or current > previous + maximum_regression:
            reasons.append('criterion_regression_' + c)
    return {'passed': not reasons, 'reasons': reasons, 'maximum_criterion_regression': maximum_regression}


def baseline_screen(metrics, median, margin):
    """Conservative cost screen before adapting a newly introduced model."""
    reasons = []
    if metrics['completion_rate'] < 1:
        reasons.append('invalid_baseline_outputs')
    if any(v['dominant_fraction_valid'] >= .95 for v in metrics['prediction_distribution'].values()):
        reasons.append('nearly_constant_baseline')
    if metrics['selection_mae'] > median['selection_mae'] + margin:
        reasons.append('baseline_exceeds_median_screen')
    return reasons


def wandb_metrics(metrics, prefix='generated_validation'):
    result = {f'{prefix}/{k}': metrics[k] for k in (
        'selection_mae', 'macro_mae_valid', 'equal_family_mae', 'completion_rate')}
    for c in CRITERIA:
        result[f'{prefix}/{c}/mae'] = metrics['by_criterion'][c]['mae']
        result[f'{prefix}/{c}/dominant_fraction'] = metrics['prediction_distribution'][c]['dominant_fraction_valid']
        result[f'{prefix}/{c}/unique_scores'] = metrics['prediction_distribution'][c]['unique']
        for band in [n / 2 for n in range(19)]:
            result[f'{prefix}/{c}/predicted_band_{band}_count'] = sum(
                n for k, n in metrics['prediction_distribution'][c]['counts'].items() if float(k) == band)
    return result


class CollapseMonitor:
    def __init__(self, threshold=.95, patience=2):
        self.threshold, self.patience = threshold, patience
        self.streaks = dict.fromkeys(CRITERIA, 0)

    def observe(self, metrics):
        for c in CRITERIA:
            collapsed = metrics['prediction_distribution'][c]['dominant_fraction_valid'] >= self.threshold
            self.streaks[c] = self.streaks[c] + 1 if collapsed else 0
        return [c for c, n in self.streaks.items() if n >= self.patience]
