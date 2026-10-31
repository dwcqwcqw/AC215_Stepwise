"""Release a completed formal model through a private Cloud Run preview and real inference.

Uses existing gcloud credentials and existing service IAM. Does not grant access.
The established service keeps its current traffic until all preview checks pass.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import urllib.request
from urllib.error import URLError

from .launch_pilot import PROJECT, PROJECT_NUMBER, api

REGION = 'us-central1'
SERVICE = 'stepwise-api'
BASE = (f'{REGION}-docker.pkg.dev/{PROJECT}/stepwise/ms3-serving-base@'
        'sha256:15f9528d0896e11b65effbe483a2e1fbafec5a6e2854e9a6f610c66b81c1fb34')


def cli(*args):
    result = subprocess.run(['gcloud', *args, '--project=' + PROJECT, '--quiet'],
                            capture_output=True, text=True)
    if result.returncode:
        print(result.stderr[-3000:], flush=True)
        result.check_returncode()
    return result.stdout


def describe():
    return json.loads(cli('run', 'services', 'describe', SERVICE, '--region=' + REGION, '--format=json'))


def iam_bindings():
    return json.loads(cli('run', 'services', 'get-iam-policy', SERVICE,
                          '--region=' + REGION, '--format=json')).get('bindings', [])


def traffic(service):
    return sorted((item.get('revisionName'), item['percent'])
                  for item in service['status']['traffic'] if item.get('percent'))


def request(url, payload=None, timeout=295):
    token = subprocess.check_output(['gcloud', 'auth', 'print-identity-token'], text=True).strip()
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload else None,
        headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response), response.headers.get('X-Request-ID')


def wait_ready(url, seconds=180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            result, request_id = request(url + '/ready', timeout=30)
            if result.get('status') == 'ready' and result.get('points') == 359:
                return result, request_id
        except (URLError, TimeoutError):
            pass
        time.sleep(5)
    raise RuntimeError('Rubric readiness did not recover within the preview deadline')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pipeline', required=True)
    parser.add_argument('--artifact-uri', required=True)
    parser.add_argument('--training-image', required=True)
    parser.add_argument('--expected-live-revision', required=True)
    parser.add_argument('--training-region', choices=['us-east1', 'us-west1', 'us-central1'], default='us-east1')
    parser.add_argument('--expected-ready-revision',
                        help='Use only to resume a reviewed, inactive preview; defaults to the live revision')
    args = parser.parse_args()
    prefix = f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/{args.pipeline}/training/attempt-'
    if not args.artifact_uri.startswith(prefix) or '@sha256:' not in args.training_image:
        raise ValueError('Require this pipeline artifact prefix and an immutable training image')
    pipeline = api(f'https://{args.training_region}-aiplatform.googleapis.com/v1/projects/{PROJECT}/'
                   f'locations/{args.training_region}/pipelineJobs/{args.pipeline}')
    if pipeline['state'] != 'PIPELINE_STATE_SUCCEEDED':
        raise ValueError('A successful formal pipeline is required before release')
    children = [t.get('executorDetail', {}).get('customJobDetail', {}).get('job')
                for t in pipeline['jobDetail']['taskDetails']]
    children = [name for name in children if name]
    if len(children) != 1:
        raise ValueError('Inspect unexpected pipeline child tasks before release')
    child = api(f'https://{args.training_region}-aiplatform.googleapis.com/v1/' + children[0])
    actual_image = child['jobSpec']['workerPoolSpecs'][0]['containerSpec']['imageUri']
    if child['state'] != 'JOB_STATE_SUCCEEDED' or actual_image != args.training_image:
        raise ValueError('Training state/image does not match the successful release input')
    before = describe()
    previous_iam = iam_bindings()
    if any('allUsers' in binding.get('members', []) or 'allAuthenticatedUsers' in binding.get('members', [])
           for binding in previous_iam):
        raise ValueError('Expected the existing private service IAM; review public access before release')
    if (before['status']['latestReadyRevisionName'] != (args.expected_ready_revision or args.expected_live_revision)
            or traffic(before) != [(args.expected_live_revision, 100)]):
        raise ValueError('The live service changed; review it before preparing another release')

    folder = Path('runtime/ms3') / args.pipeline / 'serving-release'
    model_folder = folder / '.ms3-serving-model'
    model_folder.mkdir(parents=True, exist_ok=True)
    cli('storage', 'cp', args.artifact_uri + '/result/receipt.json', str(model_folder / 'receipt.json'))
    receipt = json.loads((model_folder / 'receipt.json').read_text())
    config = receipt['config']
    progress = receipt.get('training_progress', {})
    expected_config = json.loads(Path('ms3/config-subset.json').read_text())
    expected_train = expected_config['train_limit']
    expected_test_hash = expected_config['expected_test_sha256']
    if (receipt.get('status') != 'completed' or receipt.get('artifact_uri') != args.artifact_uri
            or config['train_limit'] != expected_train or config['test_limit'] != 96
            or receipt.get('samples_used') != {'train': expected_train, 'validation': 128, 'test': 96}
            or not progress.get('planned_steps')
            or progress.get('completed_steps') != progress['planned_steps']
            or progress.get('epoch', 0) < config['epochs'] - 1e-6
            or receipt['data_audit']['train_sha256'] != expected_config['expected_training_sha256']
            or receipt['adapted']['total'] != 96
            or receipt['data_audit']['test_sha256'] != expected_test_hash):
        raise ValueError('Require a completed formal receipt on the frozen 96-record test')
    cli('storage', 'cp', '--recursive', args.artifact_uri + '/result/adapter', str(model_folder) + '/')
    weights = model_folder / 'adapter' / 'adapter_model.safetensors'
    adapter_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    (folder / 'Dockerfile').write_text(f'FROM {BASE}\n'
        'COPY .ms3-serving-model/adapter /opt/stepwise-ms3-model/adapter\n'
        'COPY .ms3-serving-model/receipt.json /opt/stepwise-ms3-model/receipt.json\n')
    (folder / '.gcloudignore').write_text('.env*\ncredentials*.json\n.vercel\n')
    (folder / 'cloudbuild.yaml').write_text(
        "steps:\n  - name: gcr.io/cloud-builders/docker\n"
        "    args: ['build', '-t', '${_IMAGE}', '.']\nimages: ['${_IMAGE}']\n"
        'options:\n  logging: CLOUD_LOGGING_ONLY\ntimeout: 1800s\n')
    tag = 'ms3-' + hashlib.sha256(args.pipeline.encode()).hexdigest()[:8]
    target_image = f'{REGION}-docker.pkg.dev/{PROJECT}/stepwise/ms3-serving:{tag}'
    build = json.loads(cli('builds', 'submit', str(folder), '--region=' + REGION,
        '--config=' + str(folder / 'cloudbuild.yaml'), '--substitutions=_IMAGE=' + target_image,
        f'--service-account=projects/{PROJECT}/serviceAccounts/stepwise-build@{PROJECT}.iam.gserviceaccount.com',
        f'--gcs-source-staging-dir=gs://{PROJECT}_cloudbuild/source', '--async', '--format=json'))
    deadline = time.monotonic() + 1900
    while build['status'] in ('QUEUED', 'WORKING', 'STATUS_UNKNOWN') and time.monotonic() < deadline:
        print(json.dumps({'release_build': build['id'], 'state': build['status']}), flush=True)
        time.sleep(20)
        build = api(f'https://cloudbuild.googleapis.com/v1/projects/{PROJECT}/locations/{REGION}/builds/' + build['id'])
    if build['status'] != 'SUCCESS':
        raise RuntimeError('Serving build did not succeed; traffic is unchanged')
    image = target_image.rsplit(':', 1)[0] + '@' + build['results']['images'][0]['digest']
    if traffic(describe()) != traffic(before):
        raise ValueError('Live traffic changed during the build; review before deployment')
    cli('run', 'deploy', SERVICE, '--region=' + REGION, '--image=' + image,
        '--cpu=4', '--memory=8Gi', '--concurrency=1', '--timeout=300',
        '--min-instances=0', '--max-instances=1', '--no-traffic', '--tag=' + tag,
        '--format=json')
    preview_service = describe()
    if iam_bindings() != previous_iam:
        raise ValueError('Service IAM changed; do not promote before review')
    preview = next(t for t in preview_service['status']['traffic'] if t.get('tag') == tag)
    revision = preview['revisionName']
    ready, ready_id = wait_ready(preview['url'])
    sample = json.loads(Path('data/ms3/demo-request.json').read_text())
    result, request_id = request(preview['url'] + '/api/research-score', sample)
    scores = result.get('scores', {})
    if (result.get('mode') != 'trained_research_scorer' or result.get('training_run_id') != receipt['wandb_run_id']
            or set(scores) != {'TR', 'CC', 'LR', 'GRA'} or not request_id
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                   not math.isfinite(v) or not 0 <= v <= 9 for v in scores.values())):
        raise ValueError('Real model/provenance/request-ID check failed; do not promote')
    template = preview_service['spec']['template']
    annotations = template.get('metadata', {}).get('annotations', {})
    spec = template['spec']
    serving_config = {'resources': spec['containers'][0].get('resources'),
        'container_concurrency': spec.get('containerConcurrency'), 'timeout_seconds': spec.get('timeoutSeconds'),
        'min_instances': annotations.get('autoscaling.knative.dev/minScale', '0'),
        'max_instances': annotations.get('autoscaling.knative.dev/maxScale'),
        'service_account': spec.get('serviceAccountName'), 'private_service_iam_unchanged': True}
    proof = {'pipeline': pipeline['name'], 'training_job': child['name'], 'training_image': actual_image,
        'artifact_uri': args.artifact_uri, 'adapter_sha256': adapter_sha,
        'serving_base': BASE, 'serving_image': image, 'build': build['id'],
        'previous_revision': args.expected_live_revision, 'revision': revision,
        'preview_url': preview['url'], 'readiness': ready, 'readiness_request_id': ready_id,
        'real_prediction': result, 'prediction_request_id': request_id, 'serving_config': serving_config}
    (folder / 'verified-preview.json').write_text(json.dumps(proof, indent=2))
    if traffic(describe()) != traffic(before):
        raise ValueError('Live traffic changed during verification; review before promotion')
    cli('run', 'services', 'update-traffic', SERVICE, '--region=' + REGION,
        '--to-revisions=' + revision + '=100', '--format=json')
    live = describe()
    if traffic(live) != [(revision, 100)]:
        raise RuntimeError('Traffic verification failed; inspect the service')
    try:
        wait_ready(live['status']['url'], seconds=90)
    except Exception:
        cli('run', 'services', 'update-traffic', SERVICE, '--region=' + REGION,
            '--to-revisions=' + args.expected_live_revision + '=100', '--format=json')
        raise RuntimeError('Live readiness failed; previous traffic was restored')
    proof.update(status='promoted', canonical_url=live['status']['url'])
    (folder / 'release-receipt.json').write_text(json.dumps(proof, indent=2))
    print(json.dumps({'release': 'promoted', 'revision': revision,
                      'receipt': str(folder / 'release-receipt.json')}), flush=True)


if __name__ == '__main__':
    main()
