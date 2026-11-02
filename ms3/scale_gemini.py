"""Run the unchanged original Gemini assessor under a fresh16-row spending guard.

Execute from the private control snapshot containing the original shared sources.
This wrapper adds preflight, per-attempt budget checks and private checkpoints.
It does not change model prompts, retrieval context, retries or generation limits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .scale_budget import review
from .gemini_budget import AttemptBudget,BudgetExhausted

OUTPUT_URI='gs://stepwise-ms3-output-238092527041/ms3-writing9-scale-20261103/gemini-control/'
REFERENCE_PLAN_SHA256='399ab22036d419b1deba0d81f3bbe9a56d46b675bb0958cd9b9489673365bf3a'
REFERENCE_RESUME_SHA256='6fd1e8a22daba52cc0e36666071b578438e6535e219363b45152125d11750d44'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def budget_review(root,plan):
    path=root/'reviewed-budget.json'
    if sha(path)!=plan['reviewed_budget_sha256']:raise ValueError('Fresh budget evidence changed')
    evidence=json.loads(path.read_text())
    return review({'potential_future_baseline_cap_usd':4},evidence['jobs'],evidence['balance'],evidence['completed_control'])


def preflight(root):
    plan=json.loads((root/'fresh-control-plan.json').read_text())
    if plan['output_uri']!=OUTPUT_URI or plan['comparison_records']!=16 or plan['new_api_cap_usd']!=4:
        raise ValueError('Only the registered16-family private USD4control is supported')
    if plan['source_wrapper_sha256']!=sha(__file__):raise ValueError('Registered control wrapper changed')
    if (sha(root/'original-comparison-plan.json')!=REFERENCE_PLAN_SHA256
        or sha(root/'original-resume-plan.json')!=REFERENCE_RESUME_SHA256):
        raise ValueError('Require the unchanged original baseline provenance')
    reference=json.loads((root/'original-comparison-plan.json').read_text())
    resume=json.loads((root/'original-resume-plan.json').read_text())
    required={k:v for k,v in reference['files_sha256'].items() if k.startswith('shared/')}
    required.update(resume['updated_control_files_sha256'])
    if any(plan['files_sha256'].get(name)!=expected for name,expected in required.items()):
        raise ValueError('Do not change the original Gemini assessment or control source')
    for name,expected in plan['files_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Frozen control input or source changed: '+name)
    freeze=json.loads((root/'candidate-freeze.json').read_text())
    if sha(root/'candidate-freeze.json')!=plan['candidate_freeze_sha256']:
        raise ValueError('Candidate freeze changed')
    if not freeze['candidate_selected_using_development_only'] or not freeze['development_spend_screen_passed'] or not freeze['actual_encoder_finetune_selected']:
        raise ValueError('The final actual Qwen fine-tune must pass development eligibility first')
    for name,expected in freeze['files_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Frozen Qwen candidate changed: '+name)
    rows=[json.loads(line) for line in (root/'comparison-rows.jsonl').open() if line.strip()]
    if len(rows)!=16 or len({r['family'] for r in rows})!=16 or digest(rows)!=freeze['fresh_records_sha256']:
        raise ValueError('Retain all16preselected distinct families')
    if (root/'baseline-started.json').exists() or (root/'api-attempt-ledger.json').exists():
        raise ValueError('Never reset or repeat an already started paid control')
    compatible=json.loads((root/'comparison-plan.json').read_text())
    screen=budget_review(root,plan)
    expected_prior=screen['planned_allowance_with_reserve_usd']-4
    if (compatible['comparison_records']!=16 or compatible['new_api_cap_usd']!=4
        or abs(compatible['prior_allowance_usd']-expected_prior)>1e-9
        or compatible['files_sha256']!=plan['files_sha256']):
        raise ValueError('Compatibility plan must retain the same sources and cumulative allowance')
    # Verify imports against the snapshot itself, not just similarly named files
    # supplied under an unrelated directory.
    source_root=Path(__file__).resolve().parent.parent
    for name in plan['files_sha256']:
        if name.startswith(('shared/','ms3/')) and sha(source_root/name)!=plan['files_sha256'][name]:
            raise ValueError('Execute from the verified original-source snapshot')
    return plan,screen


def upload(root):
    files=[str(root/name) for name in ('gemini-predictions.json','api-attempt-ledger.json',
        'baseline-started.json','baseline-completion.json','baseline-artifact-manifest.json') if (root/name).exists()]
    if files:
        subprocess.run(['gcloud','storage','cp',*files,OUTPUT_URI],stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,timeout=60,check=True)


def run(root):
    plan,screen=preflight(root)  # No auth or provider calls before every guard.
    from . import bounded_gemini as original
    actual_print=print
    class GuardedBudget(AttemptBudget):
        def __init__(self,cap,path,resume=False):
            if cap!=4 or resume:raise ValueError('Do not increase or reset the fresh control cap')
            super().__init__(cap,path,resume=False)
        def reserve(self,model,body):
            try:budget_review(root,plan)
            except (ValueError,KeyError,OSError):
                raise BudgetExhausted('Fresh funding evidence unavailable; no request sent') from None
            return super().reserve(model,body)
    def checkpoint_print(value,*args,**kwargs):
        actual_print(value,*args,**kwargs)
        try:event=json.loads(value).get('event')
        except (ValueError,TypeError,AttributeError):event=None
        if event=='gemini_baseline_progress':upload(root)
    previous_budget,previous_print=original.AttemptBudget,getattr(original,'print',None)
    previous_argv=sys.argv
    original.AttemptBudget=GuardedBudget;original.print=checkpoint_print
    sys.argv=['bounded_gemini','--root',str(root)]
    try:
        original.main()
    finally:
        original.AttemptBudget=previous_budget
        if previous_print is None:del original.print
        else:original.print=previous_print
        sys.argv=previous_argv
    names=['gemini-predictions.json','api-attempt-ledger.json','baseline-started.json','baseline-completion.json']
    manifest={'files':{name:sha(root/name) for name in names if (root/name).exists()},
        'candidate_freeze_sha256':plan['candidate_freeze_sha256'],
        'fresh_control_plan_sha256':sha(root/'fresh-control-plan.json'),
        'baseline_assessment_changed':False,'new_api_cap_usd':4,
        'planned_allowance_with_reserve_usd':screen['planned_allowance_with_reserve_usd']}
    (root/'baseline-artifact-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    upload(root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='.')
    parser.add_argument('--check-only',action='store_true',help='Verify real input/budget evidence; never authenticate or call a provider')
    args=parser.parse_args();root=Path(args.root)
    if args.check_only:
        _,screen=preflight(root)
        print(json.dumps({'event':'fresh_control_preflight_passed',**screen}),flush=True)
    else:run(root)


if __name__=='__main__':main()
