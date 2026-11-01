"""Launch one sequential A/B/C worker after a fresh cost review, with no retries.

Run with the existing authorized gcloud identity (e.g. Cloud Shell). This module
never changes IAM or creates credentials. Budget reports are private runtime files.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
import urllib.parse

from .launch_pilot import api, GPU_ENV, PROJECT, PROJECT_NUMBER

TERMINAL = {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED'}
NEW_RESERVATION = 13.


def config_bootstrap(config, output_uri):
    """Use a versioned config with an already-tested immutable training image."""
    serialized = json.dumps(config, sort_keys=True)
    return (
        'import json,pathlib,runpy,sys,tempfile\n'
        "with tempfile.TemporaryDirectory(prefix='ms3-config-') as directory:\n"
        " p=pathlib.Path(directory)/'experiment.json'\n"
        f' p.write_text({serialized!r})\n'
        f" sys.argv=['ms3.optimize_job','--output-uri',{output_uri!r},'--config',str(p)]\n"
        " runpy.run_module('ms3.optimize_job',run_name='__main__')\n"
    )


def collect_jobs():
    jobs = []
    for region in ('us-east1', 'us-west1', 'us-central1'):
        parent = f'https://{region}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{region}/customJobs'
        token = None
        while True:
            query = {'pageSize': 100}
            if token:
                query['pageToken'] = token
            page = api(parent + '?' + urllib.parse.urlencode(query))
            jobs.extend(j for j in page.get('customJobs', []) if j['createTime'] >= '2026-10-31T00:00:00Z')
            token = page.get('nextPageToken')
            if not token:
                break
    return jobs


def prior_cost(jobs):
    total, ledger = 0., []
    for job in jobs:
        if job['state'] not in TERMINAL:
            raise ValueError('An existing custom job is still active; reconcile it before another paid job')
        start, end = job.get('startTime'), job.get('endTime')
        if start and end:
            hours = (datetime.fromisoformat(end.replace('Z', '+00:00')) -
                     datetime.fromisoformat(start.replace('Z', '+00:00'))).total_seconds() / 3600
        else:
            raise ValueError('A previous job has no complete billing interval; inspect before proceeding')
        allowance = 0.
        for pool in job['jobSpec']['workerPoolSpecs']:
            accelerator = pool['machineSpec'].get('acceleratorType')
            rate = 10. if accelerator == 'NVIDIA_TESLA_A100' else 2. if accelerator == 'NVIDIA_TESLA_T4' else None
            if rate is None:
                raise ValueError('Unknown accelerator; an explicit cost review is needed')
            allowance += hours * rate * int(pool.get('replicaCount', 1))
        total += allowance
        ledger.append({'name': job['name'], 'state': job['state'], 'hours': hours,
                       'planning_allowance_usd': allowance})
    return total, ledger


def check_budget(review, resource_allowance):
    reviewed = datetime.fromisoformat(review['reviewed_at'].replace('Z', '+00:00'))
    age = (datetime.now(timezone.utc) - reviewed).total_seconds()
    if not 0 <= age <= 12 * 3600:
        raise ValueError('Cost review must be no more than 12 hours old')
    if review.get('budget_usd') != 50 or not review.get('billing_view_checked'):
        raise ValueError('Require the user-authorized USD50 budget and a checked billing view')
    reviewed_allowance = float(review['prior_spend_allowance_usd'])
    if not all(math.isfinite(v) and v >= 0 for v in (resource_allowance, reviewed_allowance)):
        raise ValueError('Require finite nonnegative cost allowances')
    prior = max(resource_allowance + 5.66651925 + 10., reviewed_allowance)
    if prior < 0 or prior + NEW_RESERVATION > 50:
        raise ValueError('Insufficient budget for the bounded pilot; no job submitted')
    return {'prior_allowance_usd': prior, 'new_reserved_usd': NEW_RESERVATION,
            'maximum_planned_total_usd': prior + NEW_RESERVATION,
            'scope': 'Conservative resource reservation, not an invoice or account-wide hard billing cap'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--build', required=True)
    parser.add_argument('--budget-review', required=True)
    parser.add_argument('--config', default='ms3/optimization.json')
    parser.add_argument('--embed-config', action='store_true',
                        help='Pass this config to a previously tested immutable image without rebuilding it')
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.parent != Path('ms3') or not config_path.is_file():
        raise ValueError('Require a versioned MS3 experiment config')
    if not re.fullmatch(r'stepwise-ms3-opt-[a-z0-9-]{1,60}', args.run):
        raise ValueError('Require a unique MS3 optimization run identifier')
    root = Path('runtime/ms3') / args.run
    root.mkdir(parents=True, exist_ok=True)
    parent = f'https://us-central1-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/customJobs'
    existing = api(parent + '?' + urllib.parse.urlencode({'filter': f'display_name="{args.run}"'})).get('customJobs', [])
    if existing:
        job = existing[0]
        print(json.dumps({'existing_job': job['name'], 'state': job['state'], 'new_job_submitted': False}))
        return
    build = api(f'https://cloudbuild.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/builds/{args.build}')
    if build['status'] != 'SUCCESS':
        raise ValueError('Build and numerical smoke checks must succeed before training')
    image = build['results']['images'][0]
    image_uri = image['name'].split(':')[0] + '@' + image['digest']
    jobs = collect_jobs()
    allowance, ledger = prior_cost(jobs)
    review = json.loads(Path(args.budget_review).read_text())
    envelope = check_budget(review, allowance)
    (root / 'prior-compute-ledger.json').write_text(json.dumps(ledger, indent=2))
    (root / 'budget-preflight.json').write_text(json.dumps(envelope, indent=2))
    print(json.dumps({'budget_preflight': envelope, 'build': args.build}), flush=True)
    if args.preflight_only:
        return
    payload = {'displayName': args.run, 'labels': {'milestone': 'ms3', 'experiment': 'optimization'},
        'jobSpec': {'serviceAccount': f'stepwise-runtime@{PROJECT}.iam.gserviceaccount.com',
            'scheduling': {'strategy': 'SPOT', 'timeout': '3000s',
                           'restartJobOnWorkerRestart': False, 'disableRetries': True},
            'workerPoolSpecs': [{'machineSpec': {'machineType': 'a2-highgpu-1g',
                'acceleratorType': 'NVIDIA_TESLA_A100', 'acceleratorCount': 1}, 'replicaCount': '1',
                'containerSpec': {'imageUri': image_uri, 'args': ['--output-uri',
                    f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.run}', '--config', args.config],
                    'env': [{'name': 'WANDB_ENTITY', 'value': 'bel472-kkr'},
                        {'name': 'WANDB_SECRET_RESOURCE', 'value': f'projects/{PROJECT_NUMBER}/secrets/stepwise-ms3-wandb/versions/1'},
                        {'name': 'MS3_RUN_NAME', 'value': args.run},
                        {'name': 'MS3_TRAIN_IMAGE', 'value': image_uri}, *GPU_ENV]}}]}}
    if args.embed_config:
        container = payload['jobSpec']['workerPoolSpecs'][0]['containerSpec']
        container['command'] = ['python', '-c']
        container['args'] = [config_bootstrap(json.loads(config_path.read_text()),
            f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.run}')]
    (root / 'job-request.json').write_text(json.dumps(payload, indent=2))
    job = api(parent, payload)
    print(json.dumps({'job': job['name'], 'state': job['state']}), flush=True)
    while True:
        (root / 'job.json').write_text(json.dumps(job, indent=2))
        if job['state'] in TERMINAL:
            break
        created = datetime.fromisoformat(job['createTime'].replace('Z', '+00:00'))
        age = (datetime.now(timezone.utc) - created).total_seconds()
        if (job['state'] in ('JOB_STATE_PENDING', 'JOB_STATE_QUEUED') and age > 900) or age > 4200:
            api('https://us-central1-aiplatform.googleapis.com/v1/' + job['name'] + ':cancel', {})
            print(json.dumps({'cancellation_requested': job['name'], 'reason': 'supervisor_deadline'}), flush=True)
        time.sleep(30)
        job = api('https://us-central1-aiplatform.googleapis.com/v1/' + job['name'])
        print(json.dumps({'state': job['state'], 'error': job.get('error')}), flush=True)
    print(json.dumps({'final_state': job['state'], 'job': job['name']}), flush=True)


if __name__ == '__main__':
    main()
