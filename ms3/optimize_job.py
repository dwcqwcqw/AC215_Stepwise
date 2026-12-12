"""One sequential A/B/C job, finite wall time, create-only MS3 artifact uploads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--config', default='ms3/optimization.json')
    args = parser.parse_args()
    from google.cloud import storage, secretmanager
    prefix_root = 'gs://stepwise-ms3-output-238092527041/'
    if not args.output_uri.startswith(prefix_root) or not args.output_uri.removeprefix(prefix_root).startswith('stepwise-ms3-opt-'):
        raise ValueError('Use a new MS3 optimization artifact prefix')
    config = json.loads(Path(args.config).read_text())
    variants = config.get('variants', ['a', 'b', 'c'])
    if not variants or len(set(variants)) != len(variants) or not set(variants) <= {'a', 'b', 'c'}:
        raise ValueError('Require unique registered variants')
    variant_ceiling = 2400 if len(variants) == 1 else 900
    if config['total_worker_timeout_seconds'] > 2700 or config['variant_timeout_seconds'] > variant_ceiling:
        raise ValueError('Worker runtime exceeds the approved experiment envelope')
    deadline = time.monotonic() + config['total_worker_timeout_seconds']
    work = Path('/tmp/stepwise-ms3-opt') / uuid.uuid4().hex
    work.mkdir(parents=True)
    attempt_uri = args.output_uri.rstrip('/') + '/attempt-' + work.name
    bucket_name, prefix = attempt_uri.removeprefix('gs://').split('/', 1)
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    secret = secretmanager.SecretManagerServiceClient().access_secret_version(name=os.environ['WANDB_SECRET_RESOURCE'])
    os.environ['WANDB_API_KEY'] = secret.payload.data.decode().strip()
    os.environ.setdefault('MS3_RUN_NAME', args.output_uri.rstrip('/').rsplit('/', 1)[1])
    source = work / 'source.parquet'
    ledger = {'artifact_uri': attempt_uri, 'variants': [], 'test_generation': False}

    def upload():
        for path in work.rglob('*'):
            if path.is_file() and path != source and 'wandb' not in path.relative_to(work).parts:
                # Files may change between checkpoints; content digests retain immutable versions.
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                blob = bucket.blob(prefix + '/snapshots/' + digest + '/' + str(path.relative_to(work)))
                if str(path) in uploaded and uploaded[str(path)] == digest:
                    continue
                blob.upload_from_string(data, if_generation_match=0)
                uploaded[str(path)] = digest

    uploaded = {}
    try:
        lock = json.loads(Path('data/ms3/sources.lock.json').read_text())['sources'][0]
        with urllib.request.urlopen(lock['url'], timeout=120) as response:
            source.write_bytes(response.read())
        if hashlib.sha256(source.read_bytes()).hexdigest() != lock['sha256']:
            raise ValueError('Source fingerprint differs')
        subprocess.run([sys.executable, '-m', 'ms3.data', '--source', str(source),
                        '--output', str(work / 'data')], check=True, timeout=180)
        subprocess.run([sys.executable, '-m', 'ms3.subset', '--data', str(work / 'data'),
                        '--config', config['base_config']], check=True, timeout=60)
        (work / 'experiment-config.json').write_text(json.dumps(config, indent=2))
        for variant in variants:
            remaining = deadline - time.monotonic()
            if remaining < 180:
                ledger['stop_reason'] = 'worker_deadline_reserve'
                break
            started = time.monotonic()
            print(json.dumps({'event': 'variant_start', 'variant': variant, 'artifact_uri': attempt_uri}), flush=True)
            try:
                result = subprocess.run([sys.executable, '-m', 'ms3.optimize', '--data', str(work / 'data'),
                    '--output', str(work / variant), '--config', args.config, '--variant', variant],
                    timeout=min(config['variant_timeout_seconds'], remaining - 120))
                status = {'variant': variant, 'exit_code': result.returncode}
            except subprocess.TimeoutExpired:
                status = {'variant': variant, 'timeout': True}
            status['elapsed_seconds'] = time.monotonic() - started
            ledger['variants'].append(status)
            (work / 'experiment-ledger.json').write_text(json.dumps(ledger, indent=2))
            upload()
            if status.get('timeout') or status.get('exit_code') != 0:
                ledger['stop_reason'] = 'variant_failed_no_automatic_retry'
                break
    finally:
        (work / 'experiment-ledger.json').write_text(json.dumps(ledger, indent=2))
        upload()
        # A compact final manifest points to the latest immutable snapshot of every file.
        manifest = {str(Path(k).relative_to(work)): {'sha256': v,
            'object': prefix + '/snapshots/' + v + '/' + str(Path(k).relative_to(work))}
            for k, v in uploaded.items()}
        bucket.blob(prefix + '/manifest.json').upload_from_string(json.dumps(manifest, indent=2), if_generation_match=0)
    print(json.dumps({'event': 'optimization_job_finished', **ledger}), flush=True)


if __name__ == '__main__':
    main()
