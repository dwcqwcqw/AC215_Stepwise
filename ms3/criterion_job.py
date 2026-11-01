"""Bounded child execution with runtime-only W&B secret and immutable receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid


def run_training_child(data, output, config, timeout):
    # Python -m puts cwd before PYTHONPATH: use the verified overlay as cwd.
    return subprocess.run([sys.executable,'-m','ms3.criterion_train','--data',str(data),
        '--output',str(output),'--config',str(config)],
        cwd=Path(__file__).resolve().parents[1],timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output-uri', required=True)
    args = parser.parse_args()
    from google.cloud import storage, secretmanager
    prefix_root = 'gs://stepwise-ms3-output-238092527041/stepwise-ms3-criterion-'
    if not args.output_uri.startswith(prefix_root):
        raise ValueError('Require a new criterion pilot output prefix')
    config = json.loads(Path(args.config).read_text())
    deadline = time.monotonic()+1050
    if config['child_timeout_seconds'] > 900 or config['main_max_steps'] > 64 or config['sanity_max_steps'] > 128:
        raise ValueError('Pilot exceeds registered runtime/step envelope')
    secret = secretmanager.SecretManagerServiceClient().access_secret_version(name=os.environ['WANDB_SECRET_RESOURCE'])
    os.environ['WANDB_API_KEY'] = secret.payload.data.decode().strip()
    bucket_name, root = args.output_uri.removeprefix('gs://').split('/', 1)
    prefix = root + '/attempt-' + uuid.uuid4().hex
    bucket = storage.Client().bucket(bucket_name)
    with tempfile.TemporaryDirectory(prefix='ms3-criterion-') as temp:
        work = Path(temp)
        source = work/'source.parquet'
        lock = json.loads(Path('data/ms3/sources.lock.json').read_text())['sources'][0]
        with urllib.request.urlopen(lock['url'], timeout=120) as response:
            source.write_bytes(response.read())
        if hashlib.sha256(source.read_bytes()).hexdigest() != lock['sha256']:
            raise ValueError('Source fingerprint changed')
        subprocess.run([sys.executable,'-m','ms3.data','--source',str(source),
            '--output',str(work/'data')],check=True,timeout=180)
        subprocess.run([sys.executable,'-m','ms3.subset','--data',str(work/'data'),
            '--config',config['base_config']],check=True,timeout=60)
        (work/'experiment-config.json').write_text(json.dumps(config,indent=2))
        ledger = {'artifact_uri':f'gs://{bucket_name}/{prefix}','test_evaluated':False}
        try:
            result = run_training_child(work/'data',work/'experiment',args.config,
                timeout=min(config['child_timeout_seconds'],max(1,deadline-time.monotonic()-90)))
            ledger['child_exit_code'] = result.returncode
        except subprocess.TimeoutExpired:
            ledger.update(child_exit_code=None,timeout=True)
        finally:
            (work/'experiment-ledger.json').write_text(json.dumps(ledger,indent=2))
            manifest = {}
            for file in work.rglob('*'):
                if not file.is_file() or file==source or 'data' in file.relative_to(work).parts or 'wandb' in file.relative_to(work).parts:
                    continue
                relative = str(file.relative_to(work))
                raw = file.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                key = prefix+'/snapshots/'+digest+'/'+relative
                bucket.blob(key).upload_from_string(raw,if_generation_match=0)
                manifest[relative] = {'sha256':digest,'object':key}
            bucket.blob(prefix+'/manifest.json').upload_from_string(json.dumps(manifest,indent=2),if_generation_match=0)
            print(json.dumps({'event':'criterion_worker_finished',**ledger}),flush=True)
        if ledger.get('child_exit_code') != 0:
            raise RuntimeError('Criterion child failed; artifacts saved, no automatic retry')


if __name__ == '__main__':
    main()
