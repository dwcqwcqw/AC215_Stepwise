"""Cloud job entrypoint: verified download -> prepare -> train/evaluate -> upload."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-url', required=True)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--output-uri', required=True)
    parser.add_argument('--config', default='ms3/config.json')
    parser.add_argument('--resume-uri', default='')
    args = parser.parse_args()
    if not args.output_uri.startswith('gs://'):
        raise ValueError('A gs:// output URI is required')
    from google.cloud import storage
    if secret_name := os.environ.get('WANDB_SECRET_RESOURCE'):
        from google.cloud import secretmanager
        secret = secretmanager.SecretManagerServiceClient().access_secret_version(name=secret_name)
        os.environ['WANDB_API_KEY'] = secret.payload.data.decode().strip()
    attempt = uuid.uuid4().hex
    work = Path('/tmp/stepwise-ms3') / attempt
    work.mkdir(parents=True, exist_ok=True)
    source = work / 'source.parquet'
    with urllib.request.urlopen(args.source_url, timeout=120) as response:
        source.write_bytes(response.read())
    if hashlib.sha256(source.read_bytes()).hexdigest() != args.source_sha256:
        raise ValueError('Source checksum mismatch')
    client = storage.Client()
    bucket_name, prefix = args.output_uri.removeprefix('gs://').split('/', 1)
    os.environ.setdefault('MS3_RUN_NAME', prefix.split('/', 1)[0])
    prefix = prefix.rstrip('/') + '/attempt-' + attempt
    os.environ['MS3_ARTIFACT_URI'] = f'gs://{bucket_name}/{prefix}'
    print(json.dumps({'event': 'attempt_started', 'artifact_uri': os.environ['MS3_ARTIFACT_URI']}), flush=True)
    bucket = client.bucket(bucket_name)
    original_error = None
    try:
        subprocess.run([sys.executable, '-m', 'ms3.data', '--source', str(source),
                        '--output', str(work / 'data')], check=True)
        if json.loads(Path(args.config).read_text()).get('training_subset'):
            subprocess.run([sys.executable, '-m', 'ms3.subset', '--data', str(work / 'data'),
                            '--config', args.config], check=True)
        subprocess.run([sys.executable, '-m', 'ms3.train', '--data', str(work / 'data'),
                        '--output', str(work / 'result'), '--config', args.config,
                        *(['--resume-uri', args.resume_uri] if args.resume_uri else [])], check=True)
    except BaseException as error:
        original_error = error
        raise
    finally:
        # Persist completed and partial artifacts; never upload runtime credentials.
        upload_errors = []
        for path in work.rglob('*'):
            if path.is_file() and path != source:
                try:
                    bucket.blob(f'{prefix}/{path.relative_to(work)}').upload_from_filename(
                        str(path), if_generation_match=0)
                except Exception as error:
                    upload_errors.append(error)
                    print(json.dumps({'event': 'artifact_upload_failed', 'error_type': type(error).__name__}), flush=True)
        if upload_errors and original_error is None:
            raise upload_errors[0]
    print(json.dumps({'status': 'completed', 'output_uri': os.environ['MS3_ARTIFACT_URI']}))


if __name__ == '__main__':
    main()
