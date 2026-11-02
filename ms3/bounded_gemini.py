"""Cloud-Shell Gemini/RAG baseline with unchanged assessment logic and attempt metering."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import types

from .gemini_budget import AttemptBudget, BudgetExhausted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True)
    p.add_argument('--procedure-freeze', action='store_true',
                   help='Run the fixed Gemini control concurrently with a preregistered train/dev-only selection procedure')
    p.add_argument('--output-uri', help='Private MS3 bucket prefix for recoverable control receipts')
    p.add_argument('--resume', action='store_true', help='Keep valid results; one explicit retry of invalid outputs after a fresh reviewed budget')
    args = p.parse_args()
    root = Path(args.root)
    output_suffix='gemini-control-resume/' if args.resume else 'gemini-control/'
    if args.output_uri and args.output_uri != 'gs://stepwise-ms3-output-238092527041/ms3-writing9-diverse-20261102/'+output_suffix:
        raise ValueError('Only the registered private MS3 output prefix is authorized')
    plan = json.loads((root/'comparison-plan.json').read_text())
    freeze = root/'candidate-freeze.json'
    if args.procedure_freeze:
        freeze=root/'selection-procedure.json'
        if not freeze.is_file() or not json.loads(freeze.read_text()).get('test_predictions_excluded_from_selection'):
            raise ValueError('Register and freeze the selection procedure before control inference')
    elif not freeze.is_file() or not json.loads(freeze.read_text()).get('candidate_selected_using_development_only'):
        raise ValueError('Freeze the development-selected candidate before baseline evaluation')
    cap=plan['new_api_cap_usd']
    prior=plan['prior_allowance_usd']
    resume_plan={}
    if args.resume:
        resume_plan=json.loads((root/'comparison-resume-plan.json').read_text())
        if hashlib.sha256((root/'comparison-plan.json').read_bytes()).hexdigest()!=resume_plan['original_plan_sha256']:
            raise ValueError('Original comparison plan changed')
        if hashlib.sha256((root/'candidate-freeze.json').read_bytes()).hexdigest()!=resume_plan['candidate_freeze_sha256']:
            raise ValueError('Selected candidate changed before control resume')
        review=json.loads((root/'reviewed-budget-resume.json').read_text())
        if hashlib.sha256((root/'reviewed-budget-resume.json').read_bytes()).hexdigest()!=resume_plan['reviewed_budget_sha256']:
            raise ValueError('Reviewed budget differs from resume protocol')
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(review['reviewed_at_utc'])).total_seconds()
        if not 0<=age<=7200 or not review['all_terminal'] or review['daily_operation_and_other_services_reserve_usd']<10:
            raise ValueError('Require fresh closed-job review and daily operation reserve')
        cap=review['new_control_total_api_cap_usd']
        prior=review['compute_allowance_usd']+review['historical_api_allowance_usd']+review['daily_operation_and_other_services_reserve_usd']
        if set(resume_plan['updated_control_files_sha256'])!={'ms3/bounded_gemini.py','ms3/gemini_budget.py'}:
            raise ValueError('Resume must not change model assessment or retrieval code')
    if prior+cap > 49 or cap > 8:
        raise ValueError('Preserve at least one dollar of the cumulative USD50 cap')
    for name, expected in plan['files_sha256'].items():
        if args.resume and name in resume_plan['updated_control_files_sha256']:
            expected=resume_plan['updated_control_files_sha256'][name]
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Comparison input changed: '+name)
    if (root/'baseline-started.json').exists() and not args.resume:
        raise ValueError('Do not repeat paid requests; explicitly audit/resume instead')
    if args.resume:
        if (root/'baseline-resume-started.json').exists():
            raise ValueError('The registered one-time resume has already started')
        for name,expected in resume_plan['initial_snapshot_sha256'].items():
            source=root/name
            if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:
                raise ValueError('Initial control results or spending changed: '+name)
            snapshot=root/'initial-control'/name
            snapshot.parent.mkdir(exist_ok=True)
            if not snapshot.exists():shutil.copyfile(source,snapshot)
            if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=expected:
                raise ValueError('Immutable pre-resume snapshot differs')
    chunks = [json.loads(line) for line in (root/'chunks.jsonl').open()]
    snapshot = hashlib.sha256(json.dumps(chunks, sort_keys=True).encode()).hexdigest()[:16]
    ready = json.loads((root/'api-ready.json').read_text())
    if snapshot != ready['chunk_snapshot']:
        raise ValueError('Official retrieval corpus differs from deployed baseline')
    mandatory = [c for c in chunks if c['task'] in ('academic_task_2', 'shared') and
                 c['kind'] in ('band_descriptor','criterion_definition','subcriterion','rating_rule')]
    mandatory = sorted({c['chunk_id']:c for c in mandatory}.values(),
                       key=lambda c:(c['criterion'],c['kind'],c.get('band') or 0,c['chunk_id']))
    context = {'index_id':ready['index_id'], 'collection':ready['collection'], 'chunks':mandatory,
        'retrieval_strategy':'complete_task2_ladders_and_subcriteria_two_official_pdfs','target_blind':True}
    # assessment_context performs the same mandatory metadata scroll for every
    # query. Materializing its identical filtered/sorted corpus avoids loading an
    # unnecessary embedding model; no rubric, ladder or definition is omitted.
    retrieval = types.ModuleType('shared.retrieval')
    retrieval.assessment_context = lambda query: deepcopy(context)
    sys.modules['shared.retrieval'] = retrieval
    os.environ.update(GOOGLE_CLOUD_PROJECT='stepwise-ac215-20261010', GOOGLE_CLOUD_LOCATION='global',
                      GEMINI_MODEL=ready['generation']['model'],
                      GEMINI_FALLBACK_MODEL=ready['generation']['fallback_model'], GEMINI_THINKING_LEVEL='LOW')
    from shared import gemini
    from shared.assessment import assess
    if gemini.PROMPT_VERSION != ready['generation']['prompt_version']:
        raise ValueError('Prompt version differs from deployed baseline')
    for c in ('TR','CC','LR','GRA'):
        if {r['band'] for r in mandatory if r['criterion']==c and r['kind']=='band_descriptor'} != set(range(10)):
            raise ValueError('Missing official score ladder')
    token_cache = {'value':None,'at':0}
    def token():
        if time.monotonic()-token_cache['at'] > 1800 or token_cache['value'] is None:
            token_cache.update(value=subprocess.check_output(['gcloud','auth','print-access-token'], text=True).strip(), at=time.monotonic())
        return token_cache['value']
    token()  # Authorize before starting; the value never leaves this process.
    gemini.access_token = token
    budget = AttemptBudget(cap, root/'api-attempt-ledger.json',resume=args.resume)
    original_stream = gemini.stream_response
    def metered_stream(url, body, bearer, timeout, deadline):
        model = re.search(r'/models/([^:]+):', url).group(1)
        identifier = budget.reserve(model, body)
        try:
            response = original_stream(url, body, bearer, timeout, deadline)
        except BaseException:
            budget.settle(identifier)
            raise
        usage = response.json().get('usageMetadata') if response.status_code == 200 else None
        budget.settle(identifier, usage)
        return response
    gemini.stream_response = metered_stream
    rows = [json.loads(line) for line in (root/'comparison-rows.jsonl').open()]
    if len(rows) != plan['comparison_records'] or len({r['family'] for r in rows}) != len(rows):
        raise ValueError('Comparison must retain one record per family')
    marker='baseline-resume-started.json' if args.resume else 'baseline-started.json'
    (root/marker).write_text(json.dumps({'records':len(rows), 'new_api_cap_usd':cap,
        'model':gemini.MODEL, 'prompt':gemini.PROMPT_VERSION, 'context_chunks':len(mandatory),
        'context_materialization':'Same mandatory metadata filter and sort as deployed assessment_context',
        'generation_max_output_tokens':16384, 'original_format_and_transport_retries_retained':True}, indent=2)+'\n')
    previous=json.loads((root/'gemini-predictions.json').read_text()) if args.resume else []
    by_id={r['id']:r for r in previous}
    if len(by_id)!=len(previous):raise ValueError('Duplicate existing control IDs')
    known={r['id']:r for r in rows}
    if any(k not in known or r['reference']!=known[k]['labels'] for k,r in by_id.items()):
        raise ValueError('Previous predictions do not align with the frozen comparison')
    results=list(previous)
    stopping = 'completed'
    def upload_progress():
        if args.output_uri:
            files=[str(root/n) for n in ('gemini-predictions.json','api-attempt-ledger.json',
                'baseline-started.json','baseline-resume-started.json','baseline-completion.json') if (root/n).exists()]
            subprocess.run(['gcloud','storage','cp',*files,args.output_uri],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60,check=True)
    for row in rows:
        old=by_id.get(row['id'])
        if old and old['prediction'] is not None:continue
        if old and old.get('previous_attempts'):
            raise ValueError('Do not repeatedly retry an invalid control output')
        started = time.monotonic()
        item = {'id':row['id'], 'reference':row['labels'], 'prediction':None}
        if old:item['previous_attempts']=[old]
        elif args.resume and row['id']==rows[len(previous)]['id']:
            item['previous_attempts']=[{'id':row['id'],'prediction':None,
                'error_type':'BudgetInterruptedAssessment','all_provider_costs_retained':True}]
        try:
            with gemini.request_budget(seconds=235):
                response = assess(row['prompt'], row['essay'])
            item.update(prediction={c['criterion']:c['score'] for c in response['criteria']},
                        model_calls=response['model_calls'])
        except BudgetExhausted:
            stopping = 'budget_guard_before_next_provider_request'
            break
        except Exception as error:
            # No exception bodies, bearer tokens or generated partial text in logs.
            item['error_type'] = type(error).__name__
        item['latency_seconds'] = time.monotonic()-started
        by_id[row['id']]=item
        results=[by_id[r['id']] for r in rows if r['id'] in by_id]
        (root/'gemini-predictions.json').write_text(json.dumps(results, indent=2)+'\n')
        upload_progress()
        print(json.dumps({'event':'gemini_baseline_progress','completed':len(results),'total':len(rows),
            'valid':item['prediction'] is not None,
            'api_allowance_usd':sum(r['charged_allowance_usd'] for r in budget.records)}), flush=True)
    # Missing predictions never become a favorable error penalty comparison.
    (root/'baseline-completion.json').write_text(json.dumps({'stopping':stopping, 'requested':len(rows),
        'completed':len(results), 'valid':sum(r['prediction'] is not None for r in results),
        'comparison_eligible':len(results)==len(rows) and all(r['prediction'] is not None for r in results),
        'api_allowance_usd':sum(r['charged_allowance_usd'] for r in budget.records)}, indent=2)+'\n')
    upload_progress()


if __name__ == '__main__':
    main()
