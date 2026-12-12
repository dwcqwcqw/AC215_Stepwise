"""Fit a regularized linear model per criterion and evaluate unseen families."""
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

from ms3.matched_data import MANIFESTS, read
from shared.calibration import CHECKPOINT, CODES, apply, validate


def preprocess(records, excluded):
    families, essays = set(excluded), set()
    train, evaluation = [], []
    for row in records:
        family, essay = row['family'], row['essay_sha256']
        x, y = row['scores'], row['labels']
        if (not all(re.fullmatch('[0-9a-f]{64}', h) for h in (family, essay))
                or family in families or essay in essays
                or len(x) != 4 or len(y) != 4
                or not all(type(v) in (float, int) and 0 <= v <= 9 and 2*v == round(2*v)
                           for v in x + y)):
            raise ValueError('Invalid or overlapping feature record')
        families.add(family)
        essays.add(essay)
        (evaluation if int(family[:8], 16) % 3 == 0 else train).append((x, y))
    return train, evaluation


def fit(train):
    # Ridge penalty of 16 on deviations from the original unit slope.
    coefficients = []
    for i in range(4):
        xs, ys = zip(*[(x[i], y[i]) for x, y in train])
        mx, my = mean(xs), mean(ys)
        slope = (16 + sum((x-mx)*(y-my) for x, y in zip(xs, ys))) / (16 + sum((x-mx)**2 for x in xs))
        coefficients.append([slope, my - slope*mx])
    return coefficients


def evaluate(evaluation, coefficients):
    errors = [[abs(a-b) for a, b in zip(apply(x, coefficients), y)] for x, y in evaluation]
    per_code = list(map(mean, zip(*errors)))
    return {'mae_by_criterion': per_code, 'mae': mean(per_code),
            'baseline_mae': mean(abs(a-b) for x, y in evaluation for a, b in zip(x, y))}


def train(source, output):
    raw = source.read_bytes()
    excluded = read(MANIFESTS / 'blind-registry.json')
    for split in ('train', 'validation'):
        excluded += read(MANIFESTS / f'{split}.json')['rows']
    rows, holdout = preprocess(map(json.loads, raw.splitlines()), {r[-1] for r in excluded})
    coefficients = fit(rows)
    model = dict(checkpoint=CHECKPOINT, criteria=list(CODES), fit_n=len(rows), eval_n=len(holdout),
                 data_sha256=hashlib.sha256(raw).hexdigest(), coefficients=coefficients,
                 metrics=evaluate(holdout, coefficients))
    print(json.dumps(model, indent=2, allow_nan=False))
    validate(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(model, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    train(Path('data/ms5/features.jsonl'), Path('runtime/ms5/calibration.json'))
