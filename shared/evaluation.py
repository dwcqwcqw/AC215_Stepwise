"""Score-agreement metrics for MS3 models and baselines (MS1 section 5).

Pure Python: used by the training container, the baselines and the unit tests.
"""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

CRITERIA = ('TR', 'CC', 'LR', 'GRA')


def criterion_band(value: float) -> int:
    """A predicted criterion score as an official whole band: clipped to 0-9, .5 rounding up."""
    return int(Decimal(str(min(9.0, max(0.0, float(value))))).quantize(Decimal('1'), rounding=ROUND_HALF_UP))


def overall_band(bands) -> float:
    """Mean of four whole bands, to the nearest half band, .25 and .75 rounding up."""
    return float((Decimal(sum(bands)) / 4 * 2).quantize(Decimal('1'), rounding=ROUND_HALF_UP) / 2)


def metrics(predictions, targets) -> dict:
    """predictions, targets: lists of {TR, CC, LR, GRA} (raw model outputs / true bands).

    Criterion: MAE of the raw output, exact agreement and within-one-band agreement
    of the rounded band. Overall: MAE, exact and within-0.5-band agreement of the
    overall band calculated from the four rounded criteria, and MAE by true band.
    """
    if len(predictions) != len(targets) or not targets: raise ValueError('Predictions and targets must be non-empty and aligned')
    n = len(targets); out = {'n': n}
    for c in CRITERIA:
        raw = [abs(float(p[c]) - float(t[c])) for p, t in zip(predictions, targets)]
        rounded = [abs(criterion_band(p[c]) - float(t[c])) for p, t in zip(predictions, targets)]
        out[c] = {'mae': sum(raw) / n, 'exact': sum(e == 0 for e in rounded) / n, 'within_1': sum(e <= 1 for e in rounded) / n}
    pred_overall = [overall_band([criterion_band(p[c]) for c in CRITERIA]) for p in predictions]
    true_overall = [overall_band([float(t[c]) for c in CRITERIA]) for t in targets]
    errors = [abs(p - t) for p, t in zip(pred_overall, true_overall)]
    by_band = defaultdict(list)
    for t, e in zip(true_overall, errors): by_band[t].append(e)
    out['overall'] = {'mae': sum(errors) / n, 'exact': sum(e == 0 for e in errors) / n,
                      'within_0_5': sum(e <= 0.5 for e in errors) / n,
                      'mae_by_true_band': {str(b): round(sum(v) / len(v), 4) for b, v in sorted(by_band.items())}}
    out['criterion_mae_mean'] = sum(out[c]['mae'] for c in CRITERIA) / len(CRITERIA)
    return out


def mean_baseline(train_targets, n: int):
    """Predict the training mean of each criterion for every essay: the floor any model must beat."""
    means = {c: sum(float(t[c]) for t in train_targets) / len(train_targets) for c in CRITERIA}
    return [dict(means) for _ in range(n)]


def flatten(result: dict, prefix: str = '') -> dict:
    """{'TR': {'mae': 0.5}} -> {'TR/mae': 0.5}, for W&B summaries."""
    flat = {}
    for key, value in result.items():
        name = f'{prefix}{key}'
        if isinstance(value, dict): flat.update(flatten(value, name + '/'))
        else: flat[name] = value
    return flat
