"""One finite criterion pilot; reuse scoped identity/image and keep cumulative USD50."""
import argparse
import base64
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.parse

from ms3.launch_optimization import collect_jobs, prior_cost, TERMINAL
from ms3.launch_pilot import api, PROJECT, PROJECT_NUMBER, GPU_ENV

FILES = ('criterion_scoring.py','criterion_train.py','criterion_job.py')


def bootstrap(config, commit, hashes, output_uri, sources):
    if not re.fullmatch('[0-9a-f]{40}',commit) or set(hashes) != set(FILES) or set(sources)!=set(FILES):
        raise ValueError('Require pinned source and exactly the registered overlay files')
    payload=base64.b64encode(gzip.compress(json.dumps({
        name:base64.b64encode(raw).decode() for name,raw in sources.items()}).encode())).decode()
    return (
        'import os,pathlib,tempfile,shutil,hashlib,base64,gzip,json,sys,runpy,importlib.util\n'
        "root=pathlib.Path(tempfile.mkdtemp(prefix='ms3-criterion-code-'))\n"
        "original=pathlib.Path(importlib.util.find_spec('ms3').origin).parent\n"
        "shutil.copytree(original,root/'ms3',ignore=shutil.ignore_patterns('__pycache__'))\n"
        f'sources=json.loads(gzip.decompress(base64.b64decode({payload!r})))\n'
        f'for name,expected in {hashes!r}.items():\n'
        ' raw=base64.b64decode(sources[name])\n'
        " if hashlib.sha256(raw).hexdigest()!=expected: raise ValueError('Source digest differs')\n"
        " (root/'ms3'/name).write_bytes(raw)\n"
        f"(root/'experiment.json').write_text({json.dumps(config,sort_keys=True)!r})\n"
        "os.environ['PYTHONPATH']=str(root)+os.pathsep+os.environ.get('PYTHONPATH','')\n"
        "sys.path.insert(0,str(root))\n"
        f"sys.argv=['ms3.criterion_job','--config',str(root/'experiment.json'),'--output-uri',{output_uri!r}]\n"
        "runpy.run_module('ms3.criterion_job',run_name='__main__')\n"
    )


def budget(review, allowance):
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(review['reviewed_at'].replace('Z','+00:00'))).total_seconds()
    if not 0 <= age <= 6*3600 or review.get('budget_usd')!=50 or not review.get('billing_view_checked'):
        raise ValueError('Require a fresh reviewed cumulative USD50 budget')
    reviewed=float(review['prior_spend_allowance_usd'])
    if not all(math.isfinite(x) and x>=0 for x in (allowance,reviewed)):
        raise ValueError('Require finite nonnegative cost allowances')
    prior=max(allowance+5.66651925+10,reviewed)
    if prior+4+2 > 50:
        raise ValueError('Insufficient budget: preserve USD4 job and USD2 comparison reserves')
    return {'prior_allowance_usd':prior,'new_job_reservation_usd':4,
        'new_api_reservation_usd':2,'maximum_planned_total_usd':prior+6,
        'is_invoice':False,'scope':'Cumulative across accounts; education credits do not reset cap'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit',required=True)
    parser.add_argument('--budget-review',required=True)
    parser.add_argument('--build',default='5efdf9af-a6ff-4c0d-ba16-229c9396e528')
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if not re.fullmatch('[0-9a-f]{40}',args.commit):
        raise ValueError('Require a full source commit')
    base=Path(__file__).resolve().parent
    config=json.loads((base/'criterion-pilot.json').read_text())
    sources={name:(base/name).read_bytes() for name in FILES}
    hashes={name:hashlib.sha256(raw).hexdigest() for name,raw in sources.items()}
    root=Path('runtime/ms3')/config['run_name']
    root.mkdir(parents=True,exist_ok=True)
    parent=f'https://us-central1-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/customJobs'
    previous=api(parent+'?'+urllib.parse.urlencode({'filter':f'display_name="{config["run_name"]}"'})).get('customJobs',[])
    if previous:
        print(json.dumps({'existing_job':previous[0]['name'],'state':previous[0]['state'],'new_job':False}),flush=True)
        return
    jobs=collect_jobs()
    allowance,ledger=prior_cost(jobs)
    envelope=budget(json.loads(Path(args.budget_review).read_text()),allowance)
    (root/'prior-compute-ledger.json').write_text(json.dumps(ledger,indent=2))
    (root/'budget-preflight.json').write_text(json.dumps(envelope,indent=2))
    print(json.dumps({'budget_preflight':envelope}),flush=True)
    if args.preflight_only:
        return
    build=api(f'https://cloudbuild.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/builds/{args.build}')
    if build['status']!='SUCCESS':
        raise ValueError('Existing numerical-check image build is not successful')
    image=build['results']['images'][0]
    image_uri=image['name'].split(':')[0]+'@'+image['digest']
    payload={'displayName':config['run_name'],'labels':{'milestone':'ms3','experiment':'criterion'},
        'jobSpec':{'serviceAccount':f'stepwise-runtime@{PROJECT}.iam.gserviceaccount.com',
            'scheduling':{'strategy':'SPOT','timeout':'1200s','restartJobOnWorkerRestart':False,'disableRetries':True},
            'workerPoolSpecs':[{'machineSpec':{'machineType':'a2-highgpu-1g','acceleratorType':'NVIDIA_TESLA_A100',
                'acceleratorCount':1},'replicaCount':'1','containerSpec':{'imageUri':image_uri,
                'command':['python','-c'],'args':[bootstrap(config,args.commit,hashes,
                    f'gs://stepwise-ms3-output-{PROJECT_NUMBER}/'+config['run_name'],sources)],
                'env':[{'name':'WANDB_ENTITY','value':'bel472-kkr'},
                    {'name':'WANDB_SECRET_RESOURCE','value':f'projects/{PROJECT_NUMBER}/secrets/stepwise-ms3-wandb/versions/1'},
                    {'name':'MS3_TRAIN_IMAGE','value':image_uri},*GPU_ENV]}}]}}
    (root/'job-request.json').write_text(json.dumps(payload,indent=2))
    job=api(parent,payload)
    print(json.dumps({'job':job['name'],'state':job['state']}),flush=True)
    while True:
        (root/'job.json').write_text(json.dumps(job,indent=2))
        if job['state'] in TERMINAL:
            break
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(job['createTime'].replace('Z','+00:00'))).total_seconds()
        if age>2400 or (job['state'] in ('JOB_STATE_PENDING','JOB_STATE_QUEUED') and age>600):
            api('https://us-central1-aiplatform.googleapis.com/v1/'+job['name']+':cancel',{})
        time.sleep(30)
        job=api('https://us-central1-aiplatform.googleapis.com/v1/'+job['name'])
        print(json.dumps({'state':job['state'],'error':job.get('error')}),flush=True)
    print(json.dumps({'final_state':job['state'],'job':job['name']}),flush=True)


if __name__=='__main__':
    main()
