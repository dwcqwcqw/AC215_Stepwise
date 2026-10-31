"""Exercise the public scorer and save a body-free deployment verification receipt."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError
import urllib.request


def request(base, path, payload=None):
    started = time.monotonic()
    req = urllib.request.Request(base + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    try:
        response = urllib.request.urlopen(req, timeout=300)
    except HTTPError as error:
        response = error
    with response:
        body = json.load(response)
        return {'status': response.status, 'request_id': response.headers.get('X-Request-ID'),
                'elapsed_ms': round((time.monotonic() - started) * 1000),
                'body': body}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='https://stepwise-one.vercel.app')
    parser.add_argument('--training-run-id', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not args.base_url.startswith('https://'):
        raise ValueError('Use the HTTPS deployment URL')
    sample_bytes = Path('data/ms3/demo-request.json').read_bytes()
    sample = json.loads(sample_bytes)
    readiness = request(args.base_url, '/api/ready')
    assert readiness['status'] == 200 and readiness['body']['points'] == 359, readiness
    result = request(args.base_url, '/api/research-score', sample)
    body = result['body']
    assert result['status'] == 200 and result['request_id'], result
    assert body['mode'] == 'trained_research_scorer', result
    assert body['training_run_id'] == args.training_run_id, result
    scores = body['scores']
    assert isinstance(scores, dict) and set(scores) == {'TR', 'CC', 'LR', 'GRA'}, result
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) and
               math.isfinite(v) and 0 <= v <= 9 for v in scores.values()), result
    failures = {}
    for name, payload in [('missing', {}), ('blank', {'prompt': ' ' * 12, 'essay': ' '}),
                          ('over_context', {'prompt': sample['prompt'], 'essay': 'word ' * 2000})]:
        check = request(args.base_url, '/api/research-score', payload)
        assert check['status'] == 422 and check['request_id'], check
        if name == 'over_context':
            assert 'context limit' in check['body'].get('detail', '').lower(), check
        failures[name] = check
    after = request(args.base_url, '/api/ready')
    assert after['status'] == 200 and after['body']['points'] == 359, after
    receipt = {'status': 'verified', 'base_url': args.base_url,
               'training_run_id': args.training_run_id,
               'sample_sha256': hashlib.sha256(sample_bytes).hexdigest(),
               'readiness_before': readiness, 'real_prediction': result,
               'input_rejections': failures, 'readiness_after': after,
               'limitation': 'One original demonstration essay; not a scoring-quality benchmark.'}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'status': 'verified', 'training_run_id': args.training_run_id,
                      'request_id': result['request_id'], 'scores': body['scores'],
                      'receipt': str(output)}))


if __name__ == '__main__':
    main()
