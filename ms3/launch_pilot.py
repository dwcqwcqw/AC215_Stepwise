"""Supervised pilot launcher: wait for a successful immutable build, then one Spot job.

Uses the already-authorized gcloud identity at runtime. No credential values are saved.
Run from the original authorized Cloud Shell terminal. Does not grant IAM privileges.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import urllib.parse
import urllib.request

PROJECT = 'stepwise-ac215-20261010'
PROJECT_NUMBER = '238092527041'
BUILD = '234ab2ee-40f5-4b60-8db9-6244281a6d7f'


def api(url, body=None, method=None):
    token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
    request = urllib.request.Request(url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'}, method=method)
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='Unique stable run name; reuse it after an uncertain submission')
    parser.add_argument('--wait-build-seconds', type=int, default=900)
    args = parser.parse_args()
    folder = Path('runtime/ms3')
    folder.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.wait_build_seconds
    while True:
        build = api(f'https://cloudbuild.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/builds/{BUILD}')
        print(json.dumps({'build_status': build['status']}), flush=True)
        if build['status'] == 'SUCCESS':
            break
        if build['status'] not in ('QUEUED', 'WORKING', 'STATUS_UNKNOWN') or time.monotonic() > deadline:
            raise RuntimeError('Build unavailable; no GPU job was started')
        time.sleep(30)
    images = build['results']['images']
    image = images[0]['name'].split(':')[0] + '@' + images[0]['digest']
    (folder / 'build-receipt.json').write_text(json.dumps(build, indent=2))
    lock = json.loads(Path('data/ms3/sources.lock.json').read_text())['sources'][0]
    parent = f'https://us-east1-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-east1/customJobs'
    query = urllib.parse.urlencode({'filter': f'display_name="{args.run}"'})
    existing = api(parent + '?' + query).get('customJobs', [])
    if existing:
        job = existing[0]
    else:
        payload = {'displayName': args.run, 'labels': {'milestone': 'ms3', 'experiment': 'pilot'},
            'jobSpec': {
                'serviceAccount': f'stepwise-runtime@{PROJECT}.iam.gserviceaccount.com',
                'scheduling': {'strategy': 'SPOT', 'timeout': '1200s', 'restartJobOnWorkerRestart': False},
                'workerPoolSpecs': [{
                    'machineSpec': {'machineType': 'n1-standard-4', 'acceleratorType': 'NVIDIA_TESLA_T4', 'acceleratorCount': 1},
                    'replicaCount': '1',
                    'containerSpec': {'imageUri': image, 'args': [
                        '--source-url', lock['url'], '--source-sha256', lock['sha256'],
                        '--output-uri', f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.run}',
                        '--config', 'ms3/pilot.json'], 'env': [
                            {'name': 'WANDB_ENTITY', 'value': 'bel472-kkr'},
                            {'name': 'WANDB_SECRET_RESOURCE', 'value': f'projects/{PROJECT_NUMBER}/secrets/stepwise-ms3-wandb/versions/1'}]}}]}}
        (folder / 'pilot-request.json').write_text(json.dumps(payload, indent=2))
        job = api(parent, payload)
    (folder / 'pilot-job.json').write_text(json.dumps(job, indent=2))
    print(json.dumps({'job': job['name'], 'state': job['state']}), flush=True)
    while job['state'] not in ('JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED'):
        time.sleep(30)
        job = api('https://us-east1-aiplatform.googleapis.com/v1/' + job['name'])
        (folder / 'pilot-job.json').write_text(json.dumps(job, indent=2))
        print(json.dumps({'job': job['name'], 'state': job['state'], 'error': job.get('error')}), flush=True)
    if job['state'] != 'JOB_STATE_SUCCEEDED':
        raise RuntimeError('Pilot did not succeed; inspect job logs before any next paid run')


if __name__ == '__main__':
    main()
