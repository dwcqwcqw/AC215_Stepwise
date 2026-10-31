"""Submit the compiled formal workflow, keeping IAM unchanged and receipts private."""
import argparse
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError

from .launch_pilot import PROJECT, PROJECT_NUMBER, api


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--spec', default='ms3/pipeline.json')
    parser.add_argument('--hours', type=float, default=4)
    parser.add_argument('--batch-size', type=int, choices=[1, 2, 4], default=1)
    parser.add_argument('--config', choices=['ms3/config.json', 'ms3/pilot.json',
                        'ms3/pilot-throughput.json'], default='ms3/config.json')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,100}', args.run):
        raise ValueError('Use a stable lowercase run ID')
    if not 0 < args.hours <= 4 or '@sha256:' not in args.image:
        raise ValueError('Require an immutable image and at most four hours of GPU time')
    region = 'us-east1'
    folder = Path('runtime/ms3') / args.run
    folder.mkdir(parents=True, exist_ok=True)
    parent = f'https://{region}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{region}/pipelineJobs'
    url = parent + '/' + args.run
    try:
        job = api(url)
    except HTTPError as error:
        if error.code != 404:
            raise
        payload = {'displayName': args.run, 'pipelineSpec': json.loads(Path(args.spec).read_text()),
            'serviceAccount': f'stepwise-runtime@{PROJECT}.iam.gserviceaccount.com',
            'labels': {'milestone': 'ms3'},
            'runtimeConfig': {
                'gcsOutputDirectory': f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.run}/pipeline',
                'parameterValues': {'project': PROJECT, 'location': region,
                    'service_account': f'stepwise-runtime@{PROJECT}.iam.gserviceaccount.com',
                    'image': args.image, 'output_uri': f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.run}/training',
                    'wandb_entity': 'bel472-kkr',
                    'wandb_secret': f'projects/{PROJECT_NUMBER}/secrets/stepwise-ms3-wandb/versions/1',
                    'timeout': f'{int(args.hours * 3600)}s', 'training_batch_size': args.batch_size,
                    'config': args.config}}}
        (folder / 'pipeline-request.json').write_text(json.dumps(payload, indent=2))
        try:
            job = api(parent + '?pipelineJobId=' + args.run, payload)
        except HTTPError as error:
            # The platform's standard error is resource metadata, not a credential.
            print(error.read().decode()[:4000], flush=True)
            raise
    while True:
        (folder / 'pipeline-job.json').write_text(json.dumps(job, indent=2))
        print(json.dumps({'pipeline': job['name'], 'state': job['state'], 'error': job.get('error')}), flush=True)
        if job['state'] in ('PIPELINE_STATE_SUCCEEDED', 'PIPELINE_STATE_FAILED', 'PIPELINE_STATE_CANCELLED', 'PIPELINE_STATE_PAUSED'):
            break
        time.sleep(30)
        job = api(url)
    if job['state'] != 'PIPELINE_STATE_SUCCEEDED':
        raise RuntimeError('Pipeline did not succeed; inspect receipts before another run')


if __name__ == '__main__':
    main()
