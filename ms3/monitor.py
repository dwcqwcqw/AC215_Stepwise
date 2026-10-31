"""Read Vertex workflow state and its training logs using existing gcloud credentials."""
import argparse
import json
from pathlib import Path
import re

from .launch_pilot import PROJECT, api


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pipeline', required=True)
    parser.add_argument('--region', choices=['us-east1', 'us-west1'], default='us-east1')
    parser.add_argument('--limit', type=int, choices=range(1, 101), default=12)
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]{1,100}', args.pipeline):
        raise ValueError('Use the submitted pipeline ID')
    base = f'https://{args.region}-aiplatform.googleapis.com/v1/'
    job = api(base + f'projects/{PROJECT}/locations/{args.region}/pipelineJobs/{args.pipeline}')
    folder = Path('runtime/ms3') / args.pipeline
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'pipeline-job.json').write_text(json.dumps(job, indent=2))
    print(json.dumps({'pipeline': job['name'], 'state': job['state'], 'error': job.get('error')}))
    for task in job.get('jobDetail', {}).get('taskDetails', []):
        name = task.get('executorDetail', {}).get('customJobDetail', {}).get('job')
        if not name:
            continue
        child = api(base + name)
        job_id = name.rsplit('/', 1)[1]
        (folder / f'custom-job-{job_id}.json').write_text(json.dumps(child, indent=2))
        print(json.dumps({'custom_job': name, 'state': child['state'], 'error': child.get('error')}))
        # This project stores logs in us-east4. Vertex training uses the ml_job
        # monitored resource, as recorded by the platform's own error/log links.
        entries = api('https://logging.googleapis.com/v2/entries:list', {
            'resourceNames': [f'projects/{PROJECT}/locations/us-east4/buckets/_Default/views/_AllLogs'],
            'filter': f'resource.type="ml_job" AND resource.labels.job_id="{job_id}"',
            'orderBy': 'timestamp desc', 'pageSize': args.limit}).get('entries', [])
        (folder / f'latest-log-entries-{job_id}.json').write_text(json.dumps(entries, indent=2))
        for entry in reversed(entries):
            message = entry.get('textPayload', json.dumps(entry.get('jsonPayload', {})))
            print(message[:1200])


if __name__ == '__main__':
    main()
