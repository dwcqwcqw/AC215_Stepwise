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
    parser.add_argument('--retry-transport-errors', action='store_true',
                        help='Retry only transport failures once and preserve the original attempts')
    args = parser.parse_args()
    if args.retry_transport_errors and not args.resume:
        raise ValueError('Transport retry requires --resume and the same deployment snapshot')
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
            if not (args.retry_transport_errors and result.get('error_type') in
                    ('URLError', 'TimeoutError', 'RemoteDisconnected')):
                results.append(result)
                continue
        started = time.monotonic()
        result = {'id': row['id'], 'reference': row['labels'], 'prediction': None}
        if row['id'] in previous:
            old = previous[row['id']]
            result['previous_attempts'] = [*old.get('previous_attempts', []),
                                         {k: v for k, v in old.items() if k != 'previous_attempts'}]
        request = urllib.request.Request(args.api.rstrip('/') + '/api/feedback',
            data=json.dumps({'prompt': row['prompt'], 'essay': row['essay']}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST')
        try:
            response = json.load(urllib.request.urlopen(request, timeout=300))
            result['prediction'] = {card['criterion']: card['score'] for card in response['criteria']}
            result['model_receipt'] = response.get('model_receipt', response.get('model_calls'))
        except Exception as error:
            result['error_type'] = type(error).__name__
            if getattr(error, 'reason', None) is not None:
                result['error_reason_type'] = type(error.reason).__name__
            if isinstance(getattr(error, 'code', None), int):
                result['http_status'] = error.code
        result['latency_ms'] = round((time.monotonic() - started) * 1000)
        results.append(result)
        (output / 'gemini-rag-predictions.json').write_text(json.dumps(results, indent=2))
        print(json.dumps({'completed': len(results), 'total': len(records),
                          'success': result['prediction'] is not None}), flush=True)
    # A resumed run can finish with reused records after its last new request.
    (output / 'gemini-rag-predictions.json').write_text(json.dumps(results, indent=2))
    metrics = evaluate([r['reference'] for r in results], [r['prediction'] for r in results])
    first = [r.get('previous_attempts', [r])[0] for r in results]
    receipt = {'api': args.api, 'readiness': readiness, 'metrics': metrics,
               'first_attempt_completion_rate': sum(r['prediction'] is not None for r in first) / len(first),
               'transport_retries': sum(len(r.get('previous_attempts', [])) for r in results),
               'limitation': 'Third-party label agreement; not examiner accuracy.'}
    (output / 'gemini-rag-metrics.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
