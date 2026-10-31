"""Submit the compiled formal workflow, keeping IAM unchanged and receipts private."""
import argparse
from datetime import datetime, timezone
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
    parser.add_argument('--strategy', choices=['SPOT', 'STANDARD'], default='SPOT')
    parser.add_argument('--region', choices=['us-east1', 'us-west1', 'us-central1'], default='us-east1')
    parser.add_argument('--machine-type', choices=['n1-standard-4', 'n1-highmem-4', 'a2-highgpu-1g'], default='n1-standard-4')
    parser.add_argument('--accelerator-type', choices=['NVIDIA_TESLA_T4', 'NVIDIA_TESLA_A100'], default='NVIDIA_TESLA_T4')
    parser.add_argument('--resume-uri', default='')
    parser.add_argument('--max-pending-seconds', type=int, default=1800)
    parser.add_argument('--config', choices=['ms3/config.json', 'ms3/pilot.json',
                        'ms3/pilot-throughput.json', 'ms3/config-subset.json'], default='ms3/config.json')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,100}', args.run):
        raise ValueError('Use a stable lowercase run ID')
    if not 0 < args.hours <= 4 or '@sha256:' not in args.image or args.max_pending_seconds <= 0:
        raise ValueError('Require an immutable image and at most four hours of GPU time')
    if (args.machine_type == 'a2-highgpu-1g') != (args.accelerator_type == 'NVIDIA_TESLA_A100'):
        raise ValueError('A100 requires the single-GPU a2-highgpu-1g machine; T4 requires an n1 machine')
    region = args.region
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
                    'config': args.config, 'strategy': args.strategy,
                    'machine_type': args.machine_type, 'accelerator_type': args.accelerator_type, 'resume_uri': args.resume_uri}}}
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
        # Spot jobs do not honor the FLEX_START max_wait_duration setting. Supervise
        # the actual CustomJob resource returned by Vertex instead of assuming a bound.
        for task in job.get('jobDetail', {}).get('taskDetails', []):
            child_name = task.get('executorDetail', {}).get('customJobDetail', {}).get('job')
            if not child_name:
                continue
            if not re.fullmatch(r'projects/\d+/locations/' + region + r'/customJobs/\d+', child_name):
                raise ValueError('Unexpected child job resource; inspect before continuing')
            child_url = f'https://{region}-aiplatform.googleapis.com/v1/' + child_name
            child = api(child_url)
            (folder / ('custom-job-' + child_name.rsplit('/', 1)[1] + '.json')).write_text(json.dumps(child, indent=2))
            print(json.dumps({'custom_job': child_name, 'state': child['state']}), flush=True)
            created = datetime.fromisoformat(child['createTime'].replace('Z', '+00:00'))
            if child['state'] in ('JOB_STATE_PENDING', 'JOB_STATE_QUEUED') and (
                    datetime.now(timezone.utc) - created).total_seconds() > args.max_pending_seconds:
                api(child_url + ':cancel', {})
                api(url + ':cancel', {})
                raise RuntimeError('Training queue deadline exceeded; cancellation requested. Verify terminal states before retrying.')
        time.sleep(30)
        job = api(url)
    if job['state'] != 'PIPELINE_STATE_SUCCEEDED':
        raise RuntimeError('Pipeline did not succeed; inspect receipts before another run')


if __name__ == '__main__':
    main()
