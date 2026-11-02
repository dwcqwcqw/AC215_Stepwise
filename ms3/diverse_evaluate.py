"""Freeze a registered development-selected scorer, then evaluate the sealed challenge."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .data import CRITERIA
from .local_baseline import rounded, text_input
from .validation import records_digest, summarize
from .writing9_diverse import load_rows
from .compare import align
from .score_stack import paired_family_interval


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_files(root, name):
    p = root/name
    if name=='mixture-4096':
        return [p/'receipt.json',root/'text-4096/models.joblib',root/'text-4096/vectorizer.joblib',
                root/'encoder-4096/models.joblib']
    if name=='encoder-4096-finetune':
        return [p/'receipt.json',p/'best.safetensors',root/'encoder-4096/head.joblib']
    files = [p/'receipt.json',p/'models.joblib']
    if name.startswith('text'): files.append(p/'vectorizer.joblib')
    return files


def freeze_candidate(root):
    from .encoder_probe import MODEL, REVISION
    target = root/'comparison/candidate-freeze.json'
    if target.exists() or (root/'comparison/candidate-predictions.json').exists():
        raise ValueError('Candidate already frozen; do not reselect after test access')
    procedure = json.loads((root/'comparison/selection-procedure.json').read_text())
    plan = json.loads((root/'comparison/comparison-plan.json').read_text())
    if file_sha(root/'comparison/selection-procedure.json') != plan['selection_procedure_sha256']:
        raise ValueError('Registered selection procedure changed')
    choices = []
    for name in ('text-4096','encoder-1024-final','encoder-4096','encoder-4096-finetune','mixture-4096'):
        path = root/name/'receipt.json'
        if not path.exists():
            raise ValueError('Finish or explicitly record the registered candidate attempt: '+name)
        r = json.loads(path.read_text())
        if r['status']!='completed':
            choices.append({'name':name,'eligible':False,'development_mae':None,
                'error_type':r.get('error_type'),'training_records':4096,'method':'partial_fine_tune',
                'validation_records_sha256':r['config']['validation_records_sha256']})
            continue
        m = r['best']['metrics'] if name.endswith('finetune') else r['validation']
        eligible = r['status']=='completed' and m['completion_rate']==1 and all(
            v['dominant_fraction_valid']<.95 for v in m['prediction_distribution'].values())
        if name.endswith('finetune') and r['best']['step']==0:
            eligible = False  # It adds no trained encoder improvement over its warm start.
        choices.append({'name':name,'eligible':eligible,'development_mae':m['selection_mae'],
            'training_records':1024 if name=='encoder-1024-final' else 4096,
            'method':'partial_fine_tune' if name.endswith('finetune') else 'frozen_heads',
            'validation_records_sha256':r.get('validation_records_sha256',r.get('config',{}).get('validation_records_sha256'))})
    digest = json.loads((root/'data/audit.json').read_text())['splits']['validation']['records_sha256']
    if any(c['validation_records_sha256'] != digest for c in choices):
        raise ValueError('Candidates used different development records')
    eligible = [c for c in choices if c['eligible']]
    if not eligible:
        raise ValueError('No eligible registered candidate')
    selected = min(eligible,key=lambda c:(c['development_mae'],c['method']=='partial_fine_tune',c['training_records'],c['name']))
    files = candidate_files(root,selected['name'])
    result = {'candidate_selected_using_development_only':True,'selected':selected,'all_candidates':choices,
        'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'base_model':MODEL,'base_revision':REVISION,'inference_code_sha256':file_sha(__file__),
        'selection_procedure':procedure,'candidate_files_sha256':{str(p):file_sha(p) for p in files},
        'comparison_records_sha256':plan['records_sha256'],'test_predictions_observed':False,
        'no_reselection_after_this_file':True}
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'candidate_frozen','selected':selected}),flush=True)
    return result


def predict(root, freeze):
    import numpy as np
    import joblib
    name = freeze['selected']['name']
    if file_sha(__file__)!=freeze['inference_code_sha256']:
        raise ValueError('Frozen inference code changed')
    rows = load_rows(root/'comparison/comparison-rows.jsonl')
    if records_digest(rows) != freeze['comparison_records_sha256']:
        raise ValueError('Sealed comparison rows changed')
    if (root/'comparison/candidate-predictions.json').exists():
        raise ValueError('Do not repeat candidate test inference')
    for path,expected in freeze['candidate_files_sha256'].items():
        if file_sha(path)!=expected:
            raise ValueError('Frozen candidate changed')
    def text_values(path):
        model = joblib.load(path/'models.joblib')
        features = joblib.load(path/'vectorizer.joblib').transform([text_input(r) for r in rows])
        by_name = {n:model['heads'][n].predict(features) for n in set(model['selected'])}
        return np.column_stack([by_name[n][:,i] for i,n in enumerate(model['selected'])])
    if name=='text-4096':
        raw = text_values(root/name)
    else:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from .encoder_probe import MODEL, REVISION, extract
        c = AutoConfig.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        c.reference_compile = False
        torch.set_num_threads(2)
        torch.mps.set_per_process_memory_fraction(.55)
        tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        encoder = AutoModel.from_pretrained(MODEL,revision=REVISION,config=c,
            dtype=torch.float32,attn_implementation='eager',local_files_only=True).to('mps').eval()
        encoder.requires_grad_(False)
        if name.endswith('finetune'):
            from .encoder_finetune import build_scorer, batch_inputs
            from safetensors.torch import load_file
            model = build_scorer(encoder,joblib.load(root/'encoder-4096/head.joblib')).to('mps')
            model.load_state_dict(load_file(str(root/name/'best.safetensors')))
            model.eval()
            values = []
            for start in range(0,len(rows),2):
                batch,mask = batch_inputs(tokenizer,rows[start:start+2],'mps')
                with torch.inference_mode(): values.extend(model(batch,mask).detach().cpu().numpy())
            raw = np.array(values)
        else:
            features = extract(encoder,tokenizer,rows,'mps')
            path = root/('encoder-4096' if name=='mixture-4096' else name)
            model = joblib.load(path/'models.joblib')
            by_name = {n:model['heads'][n].predict(features) for n in set(model['selected'])}
            raw = np.column_stack([by_name[n][:,i] for i,n in enumerate(model['selected'])])
            if name=='mixture-4096':
                r = json.loads((root/name/'receipt.json').read_text())
                w = np.array([r['encoder_weights'][c] for c in CRITERIA])
                raw = (1-w)*text_values(root/'text-4096')+w*raw
    predictions = [dict(zip(CRITERIA,v.tolist())) for v in rounded(raw)]
    history = [{'id':r['id'],'reference':r['labels'],'prediction':p,'raw_prediction':dict(zip(CRITERIA,v.tolist()))}
               for r,p,v in zip(rows,predictions,raw)]
    (root/'comparison/candidate-predictions.json').write_text(json.dumps(history,indent=2,allow_nan=False)+'\n')
    (root/'comparison/candidate-inference-receipt.json').write_text(json.dumps({
        'status':'completed','records':len(rows),'candidate_freeze_sha256':file_sha(root/'comparison/candidate-freeze.json'),
        'records_sha256':records_digest(rows),'prediction_sha256':file_sha(root/'comparison/candidate-predictions.json'),
        'finished_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    print(json.dumps({'event':'frozen_candidate_test_inference_completed','records':len(rows)}),flush=True)


def compare(root):
    freeze = json.loads((root/'comparison/candidate-freeze.json').read_text())
    rows = load_rows(root/'comparison/comparison-rows.jsonl')
    if records_digest(rows)!=freeze['comparison_records_sha256']:
        raise ValueError('Comparison rows changed')
    inference=json.loads((root/'comparison/candidate-inference-receipt.json').read_text())
    if (inference['status']!='completed' or inference['records_sha256']!=records_digest(rows)
        or inference['candidate_freeze_sha256']!=file_sha(root/'comparison/candidate-freeze.json')
        or inference['prediction_sha256']!=file_sha(root/'comparison/candidate-predictions.json')):
        raise ValueError('Candidate inference differs from its immutable receipt')
    completion = json.loads((root/'comparison/baseline-completion.json').read_text())
    if not completion['comparison_eligible']:
        raise ValueError('Incomplete Gemini control cannot establish a win')
    current = align(rows,json.loads((root/'comparison/candidate-predictions.json').read_text()))
    other = align(rows,json.loads((root/'comparison/gemini-predictions.json').read_text()))
    candidate = [r['prediction'] for r in current]
    gemini = [r['prediction'] for r in other]
    a,b = summarize(rows,candidate),summarize(rows,gemini)
    interval = paired_family_interval(rows,candidate,gemini)
    gain = b['selection_mae']-a['selection_mae']
    relative = gain/b['selection_mae'] if b['selection_mae'] else 0
    regressions = {c:a['by_criterion'][c]['mae']-b['by_criterion'][c]['mae'] for c in CRITERIA}
    target = json.loads((root/'comparison/comparison-plan.json').read_text())['success_target']
    passed = (gain>=target['absolute_mae_reduction'] and relative>=target['relative_mae_reduction_vs_same_gemini']
        and interval['mae_improvement_95_percent_interval'][0]>0
        and max(regressions.values())<=target['maximum_any_criterion_mae_regression']
        and a['valid']==len(rows)==b['valid'])
    result = {'records':len(rows),'families':len({r['family'] for r in rows}), 'selected':freeze['selected'],
        'candidate':a,'gemini':b,'mae_improvement':gain,'relative_mae_reduction':relative,
        'paired_family_bootstrap':interval,'criterion_regression_vs_gemini':regressions,
        'registered_clear_win_target_met':passed,'scope':'Diverse Writing9 site-label challenge, not independent examiner accuracy',
        'prediction_file_sha256':{n:file_sha(root/'comparison'/n) for n in ('candidate-predictions.json','gemini-predictions.json')}}
    (root/'comparison/comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'event':'fixed_comparison_completed','candidate_mae':a['selection_mae'],
        'gemini_mae':b['selection_mae'],'absolute_gain':gain,'relative_gain':relative,
        'improvement_interval':interval['mae_improvement_95_percent_interval'],'clear_win_target_met':passed}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='runtime/ms3/writing9-diverse-20261102')
    p.add_argument('--stage',choices=['freeze','predict','compare'],required=True)
    args=p.parse_args()
    root=Path(args.root)
    if args.stage=='freeze':freeze_candidate(root)
    elif args.stage=='predict':predict(root,json.loads((root/'comparison/candidate-freeze.json').read_text()))
    else:compare(root)


if __name__=='__main__':main()
