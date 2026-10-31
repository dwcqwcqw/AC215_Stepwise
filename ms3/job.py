"""Cloud job entrypoint: verified download -> prepare -> train/evaluate -> upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-url', required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--config', default='ms3/config.json')
    args = parser.parse_args()
    if not args.output_uri.startswith('gs://'):
        raise ValueError('A gs:// output URI is required')
    from google.cloud import storage
    if secret_name := os.environ.get('WANDB_SECRET_RESOURCE'):
        from google.cloud import secretmanager
        secret = secretmanager.SecretManagerServiceClient().access_secret_version(name=secret_name)
        os.environ['WANDB_API_KEY'] = secret.payload.data.decode().strip()
    work = Path('/tmp/stepwise-ms3')
    work.mkdir(exist_ok=True)
    source = work / 'source.parquet'
    with urllib.request.urlopen(args.source_url, timeout=120) as response:
        source.write_bytes(response.read())
    if hashlib.sha256(source.read_bytes()).hexdigest() != args.source_sha256:
        raise ValueError('Source checksum mismatch')
    client = storage.Client()
    bucket_name, prefix = args.output_uri.removeprefix('gs://').split('/', 1)
    bucket = client.bucket(bucket_name)
    try:
        subprocess.run([sys.executable, '-m', 'ms3.data', '--source', str(source),
                        '--output', str(work / 'data')], check=True)
        subprocess.run([sys.executable, '-m', 'ms3.train', '--data', str(work / 'data'),
                        '--output', str(work / 'result'), '--config', args.config], check=True)
    finally:
        # Persist completed and partial artifacts; never upload runtime credentials.
        for path in work.rglob('*'):
            if path.is_file() and path != source:
                bucket.blob(f'{prefix.rstrip("/")}/{path.relative_to(work)}').upload_from_filename(str(path))
    print(json.dumps({'status': 'completed', 'output_uri': args.output_uri}))


if __name__ == '__main__':
    main()
