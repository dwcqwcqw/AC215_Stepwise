"""Held-out label agreement. These metrics do not prove examiner accuracy."""
import math
from .data import CRITERIA


def evaluate(references, predictions):
    if not references or len(references) != len(predictions):
        raise ValueError('Equal nonempty reference and prediction lists required')
    result = {'total': len(references), 'valid': 0, 'by_criterion': {}}
    valid = []
    for reference, prediction in zip(references, predictions):
        if isinstance(prediction, dict) and all(
            isinstance(prediction.get(k), (float, int)) and not isinstance(prediction[k], bool)
            and math.isfinite(prediction[k]) and 0 <= prediction[k] <= 9 for k in CRITERIA
        ):
            valid.append((reference, prediction))
    result['valid'] = len(valid)
    result['completion_rate'] = len(valid) / len(references)
    for criterion in CRITERIA:
        errors = [p[criterion] - r[criterion] for r, p in valid]
        result['by_criterion'][criterion] = {
            'mae': sum(map(abs, errors)) / len(errors) if errors else None,
            'bias': sum(errors) / len(errors) if errors else None,
            'within_half_band_valid': sum(abs(e) <= .5 for e in errors) / len(errors) if errors else None,
            'within_half_band_all': sum(abs(e) <= .5 for e in errors) / len(references),
        }
    result['macro_mae_valid'] = sum(v['mae'] for v in result['by_criterion'].values()) / 4 if valid else None
    return result
