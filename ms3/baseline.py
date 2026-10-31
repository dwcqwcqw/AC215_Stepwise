"""Evaluate the existing deployed Gemini/RAG API on the same held-out records.

Example-level evidence stays in ignored runtime storage. Limit paid inference calls
explicitly; failures count against completion and all-record agreement.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request
from .metrics import evaluate
from .train import read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', required=True)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--api', default='https://stepwise-one.vercel.app')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.limit <= 96:
        raise ValueError('Explicit inference budget requires 1 to 96 records')
    records = read_rows(args.test, args.limit)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    readiness = json.load(urllib.request.urlopen(args.api.rstrip('/') + '/api/ready', timeout=90))
    previous = {}
    if args.resume and (output / 'gemini-rag-predictions.json').is_file():
        old = json.loads((output / 'gemini-rag-metrics.json').read_text())
        if old['api'] != args.api or old['readiness'] != readiness:
            raise ValueError('Deployment changed; do not mix baseline versions')
        previous = {row['id']: row for row in json.loads((output / 'gemini-rag-predictions.json').read_text())}
    results = []
    for row in records:
        if row['id'] in previous:
            result = previous[row['id']]
            if result['reference'] != row['labels']:
                raise ValueError('Reference labels changed; do not reuse this prediction')
            results.append(result)
            continue
        started = time.monotonic()
        result = {'id': row['id'], 'reference': row['labels'], 'prediction': None}
        request = urllib.request.Request(args.api.rstrip('/') + '/api/feedback',
            data=json.dumps({'prompt': row['prompt'], 'essay': row['essay']}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        try:
            response = json.load(urllib.request.urlopen(request, timeout=300))
            result['prediction'] = {card['criterion']: card['score'] for card in response['criteria']}
            result['model_receipt'] = response.get('model_receipt', response.get('model_calls'))
        except Exception as error:
            result['error_type'] = type(error).__name__
        result['latency_ms'] = round((time.monotonic() - started) * 1000)
        results.append(result)
        (output / 'gemini-rag-predictions.json').write_text(json.dumps(results, indent=2))
        print(json.dumps({'completed': len(results), 'total': len(records),
                          'success': result['prediction'] is not None}), flush=True)
    metrics = evaluate([r['reference'] for r in results], [r['prediction'] for r in results])
    receipt = {'api': args.api, 'readiness': readiness, 'metrics': metrics,
               'limitation': 'Third-party label agreement; not examiner accuracy.'}
    (output / 'gemini-rag-metrics.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
