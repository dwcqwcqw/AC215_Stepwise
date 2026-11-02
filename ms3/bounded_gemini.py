"""Cloud-Shell Gemini/RAG baseline with unchanged assessment logic and attempt metering."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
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
    args = p.parse_args()
    root = Path(args.root)
    if args.output_uri and args.output_uri != 'gs://stepwise-ms3-output-238092527041/ms3-writing9-diverse-20261102/gemini-control/':
        raise ValueError('Only the registered private MS3 output prefix is authorized')
    plan = json.loads((root/'comparison-plan.json').read_text())
    freeze = root/'candidate-freeze.json'
    if args.procedure_freeze:
        freeze=root/'selection-procedure.json'
        if not freeze.is_file() or not json.loads(freeze.read_text()).get('test_predictions_excluded_from_selection'):
            raise ValueError('Register and freeze the selection procedure before control inference')
    elif not freeze.is_file() or not json.loads(freeze.read_text()).get('candidate_selected_using_development_only'):
        raise ValueError('Freeze the development-selected candidate before baseline evaluation')
    if plan['prior_allowance_usd']+plan['new_api_cap_usd'] > 49 or plan['new_api_cap_usd'] > 5:
        raise ValueError('Preserve at least one dollar of the cumulative USD50 cap')
    for name, expected in plan['files_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Comparison input changed: '+name)
    if (root/'baseline-started.json').exists():
        raise ValueError('Do not repeat paid requests; explicitly audit/resume instead')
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
    budget = AttemptBudget(plan['new_api_cap_usd'], root/'api-attempt-ledger.json')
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
    (root/'baseline-started.json').write_text(json.dumps({'records':len(rows), 'new_api_cap_usd':plan['new_api_cap_usd'],
        'model':gemini.MODEL, 'prompt':gemini.PROMPT_VERSION, 'context_chunks':len(mandatory),
        'context_materialization':'Same mandatory metadata filter and sort as deployed assessment_context',
        'generation_max_output_tokens':16384, 'original_format_and_transport_retries_retained':True}, indent=2)+'\n')
    results = []
    stopping = 'completed'
    def upload_progress():
        if args.output_uri:
            files=[str(root/n) for n in ('gemini-predictions.json','api-attempt-ledger.json',
                'baseline-started.json','baseline-completion.json') if (root/n).exists()]
            subprocess.run(['gcloud','storage','cp',*files,args.output_uri],
                           stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=60,check=True)
    for row in rows:
        started = time.monotonic()
        item = {'id':row['id'], 'reference':row['labels'], 'prediction':None}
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
        results.append(item)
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
