"""Freeze Qwen on development only, then one immutable, paired held-out comparison."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from .data import CRITERIA
from .validation import records_digest,summarize
from .writing9_diverse import load_rows
from .qwen_numeric import MODEL,REVISION


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(root):
    output=root/'qwen-comparison';output.mkdir(exist_ok=True)
    target=output/'candidate-freeze.json'
    if target.exists():raise ValueError('Qwen candidate already frozen')
    frozen=root/'qwen-numeric-1024';fine=root/'qwen-numeric-1024-finetune'
    initial=json.loads((frozen/'receipt.json').read_text())
    if initial['status']!='completed':raise ValueError('Qwen frozen head incomplete')
    candidates=[{'name':frozen.name,'mae':initial['validation']['selection_mae'],'actual_finetune':False}]
    if (fine/'receipt.json').exists():
        result=json.loads((fine/'receipt.json').read_text())
        if result['status']=='completed':
            candidates.append({'name':fine.name,'mae':result['best']['mae'],
                               'actual_finetune':result['actual_encoder_finetune_selected']})
    elif not (fine/'failure.json').exists():
        raise ValueError('Registered adapter experiment has not completed or recorded failure')
    chosen=min(candidates,key=lambda c:(c['mae'],c['actual_finetune']))
    files=[frozen/'receipt.json']
    if chosen['actual_finetune']:
        files += [fine/'receipt.json',fine/'adapter/adapter_config.json',fine/'adapter/adapter_model.safetensors',fine/'head.safetensors',frozen/'head.joblib']
    else:files += [frozen/'models.joblib']
    result={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'model':MODEL,'revision':REVISION,
        'selected':chosen,'all_candidates':candidates,'selection':'Lowest development MAE, frozen wins ties; no held-out errors read',
        'actual_encoder_finetune_selected':chosen['actual_finetune'],'candidate_selected_using_development_only':True,
        'comparison_records_sha256':json.loads((root/'comparison/candidate-freeze.json').read_text())['comparison_records_sha256'],
        'files_sha256':{str(p.relative_to(root)):sha(p) for p in files},
        'scoring_source_sha256':sha(Path(__file__).with_name('qwen_numeric.py')),
        'inference_source_sha256':sha(__file__),
        'additional_model_comparison_disclosed':True,
        'inference_rule':'One Qwen inference on same32 fixed Gemini control. All Qwen training/selection completed before first current-test error read. Original research-control candidate remains unchanged.',
        'multiplicity_gate':'Also require positive lower endpoint of a 97.5% paired-family interval for deployment, alongside the originally declared95% threshold. Two selected models share this pilot; no independent replication claim.'}
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'qwen_candidate_frozen','selected':chosen}),flush=True)


def load_freeze(root):
    freeze=json.loads((root/'qwen-comparison/candidate-freeze.json').read_text())
    if sha(__file__)!=freeze['inference_source_sha256'] or sha(Path(__file__).with_name('qwen_numeric.py'))!=freeze['scoring_source_sha256']:
        raise ValueError('Frozen Qwen scoring source changed')
    for name,expected in freeze['files_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Frozen Qwen artifact changed')
    rows=load_rows(root/'comparison/comparison-rows.jsonl')
    if records_digest(rows)!=freeze['comparison_records_sha256']:raise ValueError('Fixed comparison changed')
    return freeze,rows


def predict(root,device):
    import joblib
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from peft import PeftModel
    from .qwen_numeric import load_base,extract,batch_inputs,build_numeric_scorer
    from .local_baseline import rounded
    output=root/'qwen-comparison';target=output/'candidate-predictions.json'
    if target.exists():raise ValueError('Do not repeat Qwen held-out inference')
    freeze,rows=load_freeze(root)
    tokenizer,base=load_base(device)
    if freeze['actual_encoder_finetune_selected']:
        fine=root/freeze['selected']['name']
        base=PeftModel.from_pretrained(base,fine/'adapter',local_files_only=True).eval()
        scorer=build_numeric_scorer(base,joblib.load(root/'qwen-numeric-1024/head.joblib')).to(device)
        scorer.load_state_dict(load_file(str(fine/'head.safetensors')),strict=False);scorer.eval()
        values=[]
        with torch.inference_mode():
            for row in rows:
                batch,mask=batch_inputs(tokenizer,[row],device)
                values.append(scorer(batch,mask).detach().cpu().numpy()[0])
        raw=np.stack(values)
    else:
        features=extract(base,tokenizer,rows,device)
        heads=joblib.load(root/'qwen-numeric-1024/models.joblib')
        raw=np.column_stack([heads['heads'][a].predict(features)[:,i] for i,a in enumerate(heads['selected'])])
    predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded(raw)]
    target.write_text(json.dumps([{'id':r['id'],'reference':r['labels'],'prediction':p}
        for r,p in zip(rows,predictions)],indent=2,allow_nan=False)+'\n')
    (output/'inference-receipt.json').write_text(json.dumps({'status':'completed','records':len(rows),
        'candidate_freeze_sha256':sha(output/'candidate-freeze.json'),'prediction_sha256':sha(target),
        'records_sha256':records_digest(rows),'finished_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    print(json.dumps({'event':'qwen_heldout_inference_completed','records':len(rows)}),flush=True)


def paired_intervals(rows,candidate,baseline):
    import numpy as np
    # Registered sample is one record per family; reject a changed estimand.
    if len({r['family'] for r in rows})!=len(rows):raise ValueError('Expected one essay per family')
    differences=np.array([sum(abs(b[c]-r['labels'][c])-abs(a[c]-r['labels'][c]) for c in CRITERIA)/4
                          for r,a,b in zip(rows,candidate,baseline)])
    rng=np.random.default_rng(215)
    draws=differences[rng.integers(0,len(rows),size=(20000,len(rows)))].mean(1)
    return {'draws':20000,'seed':215,'unit':'prompt_family',
        '95_percent':np.quantile(draws,[.025,.975]).tolist(),
        '97_5_percent':np.quantile(draws,[.0125,.9875]).tolist()}


def compare(root):
    from .compare import align
    freeze,rows=load_freeze(root);output=root/'qwen-comparison'
    target=output/'quality-comparison.json'
    if target.exists():raise ValueError('Qwen fixed comparison already recorded')
    receipt=json.loads((output/'inference-receipt.json').read_text())
    if (receipt['status']!='completed' or receipt['records_sha256']!=records_digest(rows)
        or receipt['candidate_freeze_sha256']!=sha(output/'candidate-freeze.json')
        or receipt['prediction_sha256']!=sha(output/'candidate-predictions.json')):
        raise ValueError('Qwen inference receipt mismatch')
    completion=json.loads((root/'comparison/baseline-completion.json').read_text())
    if not completion['comparison_eligible']:raise ValueError('All fixed Gemini controls must be valid')
    manifest=json.loads((root/'comparison/resume-artifact-manifest.json').read_text())
    if sha(root/'comparison/gemini-predictions.json')!=manifest['files']['gemini-predictions.json']:
        raise ValueError('Complete Gemini control changed')
    current=align(rows,json.loads((output/'candidate-predictions.json').read_text()))
    other=align(rows,json.loads((root/'comparison/gemini-predictions.json').read_text()))
    a=[r['prediction'] for r in current];b=[r['prediction'] for r in other]
    ma,mb=summarize(rows,a),summarize(rows,b)
    if ma['valid']!=32 or mb['valid']!=32:raise ValueError('Both models must have32valid predictions')
    interval=paired_intervals(rows,a,b)
    gain=mb['selection_mae']-ma['selection_mae'];relative=gain/mb['selection_mae'] if mb['selection_mae'] else 0
    regressions={c:ma['by_criterion'][c]['mae']-mb['by_criterion'][c]['mae'] for c in CRITERIA}
    passed=(gain>=.15 and relative>=.10 and interval['95_percent'][0]>0 and
            interval['97_5_percent'][0]>0 and max(regressions.values())<=.10)
    result={'candidate_model':MODEL,'model_revision':REVISION,'records':len(rows),'families':len(rows),
        'actual_encoder_finetune_selected':freeze['actual_encoder_finetune_selected'],'selected':freeze['selected'],
        'candidate':ma,'gemini':mb,'mae_improvement':gain,'relative_mae_reduction':relative,
        'paired_family_bootstrap':interval,'criterion_regression_vs_gemini':regressions,
        'registered_clear_win_target_met':passed,'additional_model_comparison_disclosed':True,
        'deployment_quality_eligible':passed and freeze['actual_encoder_finetune_selected'],
        'scope':'Diverse Writing9 site-label pilot, not examiner calibration. Two preregistered selected-model comparisons share the same32-family Gemini control; no independent replication claim.',
        'freeze_sha256':sha(output/'candidate-freeze.json'),'baseline_prediction_sha256':sha(root/'comparison/gemini-predictions.json')}
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'qwen_fixed_comparison_completed','candidate_mae':ma['selection_mae'],
        'gemini_mae':mb['selection_mae'],'clear_win':passed,'deployment_quality_eligible':result['deployment_quality_eligible']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='runtime/ms3/writing9-diverse-20261102')
    p.add_argument('--stage',choices=['freeze','predict','compare'],required=True)
    p.add_argument('--device',choices=['mps','cpu'],default='mps')
    args=p.parse_args();root=Path(args.root)
    if args.stage=='freeze':freeze(root)
    elif args.stage=='predict':predict(root,args.device)
    else:compare(root)


if __name__=='__main__':main()
