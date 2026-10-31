"""Training-median reference: tests whether label agreement exceeds a constant guess."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from .metrics import evaluate
from .train import read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    train = read_rows(args.train, 10**9)
    test = read_rows(args.test, 96)
    scores = {key: statistics.median(r['labels'][key] for r in train)
              for key in ('TR', 'CC', 'LR', 'GRA')}
    result = {'predictor': 'Per-criterion training median; does not inspect essay content',
        'training_pool_rows': len(train),
        'training_pool_sha256': hashlib.sha256(Path(args.train).read_bytes()).hexdigest(),
        'test_pool_sha256': hashlib.sha256(Path(args.test).read_bytes()).hexdigest(),
        'selected_id_sha256': hashlib.sha256('\n'.join(r['id'] for r in test).encode()).hexdigest(),
        'constant_prediction': scores,
        'metrics': evaluate([r['labels'] for r in test], [scores for _ in test]),
        'limitation': 'Third-party label agreement. This reference exposes the effect of label priors.'}
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({'constant_prediction': scores, 'macro_mae': result['metrics']['macro_mae_valid']}))


if __name__ == '__main__':
    main()
