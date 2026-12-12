"""Development-only scale selection and one fresh, sealed 16-family comparison."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from .data import CRITERIA
from .validation import records_digest,summarize
from .writing9_diverse import load_rows
from .qwen_numeric import MODEL,REVISION
from .qwen_evaluate import eligible,fine_diagnostics,paired_intervals


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def head_init(root):
    import joblib
    import numpy as np
    from .qwen_head_init import combine
    from .local_baseline import rounded
    original=root/'frozen-4096';target=root/'selected-head-4096';target.mkdir(exist_ok=False)
    receipt=json.loads((original/'receipt.json').read_text())
    models=joblib.load(original/'models.joblib');head=combine(models['heads'],models['selected'])
    features=np.load(original/'features.npy');x=features[4096:]
    expected=np.column_stack([models['heads'][a].predict(x)[:,i] for i,a in enumerate(models['selected'])])
    actual=head.predict(x);difference=float(np.abs(actual-expected).max())
    if difference>1e-5 or not np.array_equal(rounded(actual),rounded(expected)):
        raise ValueError('Selected scale head is not equivalent to its per-trait CV heads')
    joblib.dump(head,target/'head.joblib');(target/'features.npy').symlink_to('../frozen-4096/features.npy')
    receipt.update(parent_receipt_sha256=sha(original/'receipt.json'),
        head_combination_maximum_difference=difference,head_initialization='Equivalent per-trait training-CV selected rows')
    (target/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def frozen_metrics(root):
    receipt=json.loads((root/'frozen-4096/receipt.json').read_text())
    if receipt['status']!='completed' or receipt['training_essays']!=4096:raise ValueError('Scale head incomplete')
    plan=json.loads((root/'scale-plan.json').read_text())
    if receipt['training_records_sha256']!=plan['training_records_sha256'] or receipt['validation_records_sha256']!=plan['development_records_sha256']:
        raise ValueError('Scale data differs from its locked plan')
    return receipt


def freeze(root):
    target=root/'comparison';target.mkdir(exist_ok=True)
    if (target/'candidate-freeze.json').exists():raise ValueError('Do not repeat final scale selection')
    initial=frozen_metrics(root);diagnostics={'frozen-4096':{'validation':initial['validation']}}
    candidates=[{'name':'frozen-4096','mae':initial['validation']['selection_mae'],
                 'actual_finetune':False,'eligible':eligible(initial['validation'])}]
    fine=root/'finetune-4096'
    if (fine/'receipt.json').exists():
        result=json.loads((fine/'receipt.json').read_text())
        if result['status']=='completed':
            warm=root/'selected-head-4096'
            if (Path(result['frozen_source']).resolve()!=warm.resolve()
                or result['training_records_sha256']!=initial['training_records_sha256']
                or result['validation_records_sha256']!=initial['validation_records_sha256']
                or result['source_sha256']!=sha(Path(__file__).with_name('qwen_numeric.py'))):
                raise ValueError('Scale adapter source or warm-start data differs')
            warm_receipt=json.loads((warm/'receipt.json').read_text())
            if warm_receipt['parent_receipt_sha256']!=sha(root/'frozen-4096/receipt.json'):
                raise ValueError('Scale adapter warm-start receipt changed')
            metrics,actual,proof=fine_diagnostics(root,fine,result)
            diagnostics[fine.name]={'validation':metrics,'selected_adapter_proof':proof}
            candidates.append({'name':fine.name,'mae':metrics['selection_mae'],
                               'actual_finetune':actual,'eligible':eligible(metrics)})
    elif not (fine/'failure.json').exists():raise ValueError('Wait for the registered scale adapter control')
    valid=[c for c in candidates if c['eligible']]
    if not valid:raise ValueError('No complete, noncollapsed scale candidate')
    selected=min(valid,key=lambda c:(c['mae'],c['actual_finetune']))
    plan=json.loads((root/'scale-plan.json').read_text());rows=load_rows(root/'comparison-rows.jsonl')
    if len(rows)!=16 or len({r['family'] for r in rows})!=16 or records_digest(rows)!=plan['primary_fresh_test']['records_sha256']:
        raise ValueError('Fresh test must retain all16preselected families')
    old=Path('runtime/ms3/writing9-diverse-20261102')
    old_rows=load_rows(old/'comparison/comparison-rows.jsonl')
    if {r['id'] for r in rows}&{r['id'] for r in old_rows} or {r['family'] for r in rows}&{r['family'] for r in old_rows}:
        raise ValueError('Fresh test overlaps the previously evaluated32families')
    previous=json.loads((old/'qwen-comparison/candidate-freeze.json').read_text())
    old_metrics=json.loads((old/'qwen-comparison/development-diagnostics.json').read_text())[previous['selected']['name']]['validation']
    current=diagnostics[selected['name']]['validation']
    regressions={c:current['by_criterion'][c]['mae']-old_metrics['by_criterion'][c]['mae'] for c in CRITERIA}
    spend_screen=selected['mae']<=1.29248046875-.03 and max(regressions.values())<=.1
    (target/'development-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    files=[root/'scale-plan.json',root/'comparison-rows.jsonl',target/'development-diagnostics.json',
           root/'frozen-4096/receipt.json']
    if selected['name']=='finetune-4096':
        files += [fine/n for n in ['receipt.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','head.safetensors']]
        files += [root/'selected-head-4096/head.joblib',root/'selected-head-4096/receipt.json']
    else:files.append(root/'frozen-4096/models.joblib')
    result={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'model':MODEL,'revision':REVISION,
        'selected':selected,'all_candidates':candidates,'candidate_selected_using_development_only':True,
        'actual_encoder_finetune_selected':selected['actual_finetune'],'development_spend_screen_passed':spend_screen,
        'development_gain_vs_previous':1.29248046875-selected['mae'],'development_trait_regressions':regressions,
        'new_paid_baseline_requires_fresh_budget_review':True,'fresh_records_sha256':records_digest(rows),
        'files_sha256':{str(p.relative_to(root)):sha(p) for p in files},
        'inference_source_sha256':sha(__file__),'numeric_source_sha256':sha(Path(__file__).with_name('qwen_numeric.py')),
        'prior32_not_reused_for_selection_or_confirmation':True,'scope':'Second small site-label pilot; all earlier negative results remain disclosed'}
    (target/'candidate-freeze.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'scale_candidate_frozen','selected':selected,'development_spend_screen_passed':spend_screen}),flush=True)


def load_freeze(root):
    freeze=json.loads((root/'comparison/candidate-freeze.json').read_text())
    if sha(__file__)!=freeze['inference_source_sha256'] or sha(Path(__file__).with_name('qwen_numeric.py'))!=freeze['numeric_source_sha256']:
        raise ValueError('Frozen scale inference source changed')
    for name,expected in freeze['files_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Scale candidate or inputs changed')
    rows=load_rows(root/'comparison-rows.jsonl')
    if records_digest(rows)!=freeze['fresh_records_sha256']:raise ValueError('Fresh records changed')
    return freeze,rows


def predict(root):
    import joblib
    import numpy as np
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from .qwen_numeric import load_base,build_numeric_scorer,batch_inputs,extract
    from .local_baseline import rounded
    freeze,rows=load_freeze(root);output=root/'comparison'
    if not freeze['development_spend_screen_passed']:raise ValueError('Preserve fresh test when development screen fails')
    if (output/'candidate-predictions.json').exists():raise ValueError('Do not repeat fresh scale test inference')
    tokenizer,base=load_base('mps')
    if freeze['selected']['name']=='finetune-4096':
        base=PeftModel.from_pretrained(base,root/'finetune-4096/adapter',local_files_only=True).eval()
        model=build_numeric_scorer(base,joblib.load(root/'selected-head-4096/head.joblib')).to('mps')
        model.load_state_dict(load_file(str(root/'finetune-4096/head.safetensors')),strict=False);model.eval()
        values=[]
        with torch.inference_mode():
            for row in rows:
                batch,mask=batch_inputs(tokenizer,[row],'mps');values.append(model(batch,mask).detach().cpu().numpy()[0])
        raw=np.stack(values)
    else:
        features=extract(base,tokenizer,rows,'mps',batch_size=1)
        heads=joblib.load(root/'frozen-4096/models.joblib')
        raw=np.column_stack([heads['heads'][a].predict(features)[:,i] for i,a in enumerate(heads['selected'])])
    predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded(raw)]
    path=output/'candidate-predictions.json'
    path.write_text(json.dumps([{'id':r['id'],'reference':r['labels'],'prediction':p}
        for r,p in zip(rows,predictions)],indent=2,allow_nan=False)+'\n')
    (output/'inference-receipt.json').write_text(json.dumps({'status':'completed','records':len(rows),
        'candidate_freeze_sha256':sha(output/'candidate-freeze.json'),'prediction_sha256':sha(path),
        'records_sha256':records_digest(rows),'finished_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    print(json.dumps({'event':'fresh_scale_inference_completed','records':len(rows),'test_errors_not_displayed':True}),flush=True)


def compare(root):
    from .compare import align
    freeze,rows=load_freeze(root);output=root/'comparison';target=output/'quality-comparison.json'
    if target.exists():raise ValueError('Fresh comparison already recorded')
    inference=json.loads((output/'inference-receipt.json').read_text())
    if inference['candidate_freeze_sha256']!=sha(output/'candidate-freeze.json') or inference['prediction_sha256']!=sha(output/'candidate-predictions.json') or inference['records_sha256']!=records_digest(rows):
        raise ValueError('Fresh inference receipt mismatch')
    completion=json.loads((output/'baseline-completion.json').read_text())
    if completion.get('comparison_eligible') is not True or completion['valid']!=16:raise ValueError('Full16valid Gemini controls required')
    manifest=json.loads((output/'baseline-artifact-manifest.json').read_text())
    if sha(output/'gemini-predictions.json')!=manifest['files']['gemini-predictions.json']:raise ValueError('Fresh Gemini outputs changed')
    a=[r['prediction'] for r in align(rows,json.loads((output/'candidate-predictions.json').read_text()))]
    b=[r['prediction'] for r in align(rows,json.loads((output/'gemini-predictions.json').read_text()))]
    ma,mb=summarize(rows,a),summarize(rows,b)
    if ma['valid']!=16 or mb['valid']!=16:raise ValueError('Both systems must retain all16valid outputs')
    interval=paired_intervals(rows,a,b);gain=mb['selection_mae']-ma['selection_mae']
    relative=gain/mb['selection_mae'] if mb['selection_mae'] else 0
    regressions={c:ma['by_criterion'][c]['mae']-mb['by_criterion'][c]['mae'] for c in CRITERIA}
    passed=gain>=.15 and relative>=.10 and interval['95_percent'][0]>0 and interval['97_5_percent'][0]>0 and max(regressions.values())<=.1
    result={'evaluation_protocol':'writing9-scale-20261103-fresh16','candidate_model':MODEL,'model_revision':REVISION,
        'records':16,'families':16,'selected':freeze['selected'],'actual_encoder_finetune_selected':freeze['actual_encoder_finetune_selected'],
        'candidate':ma,'gemini':mb,'mae_improvement':gain,'relative_mae_reduction':relative,
        'paired_family_bootstrap':interval,'criterion_regression_vs_gemini':regressions,
        'registered_clear_win_target_met':passed,'additional_model_comparison_disclosed':True,
        'deployment_quality_eligible':passed and freeze['actual_encoder_finetune_selected'],
        'freeze_sha256':sha(output/'candidate-freeze.json'),'baseline_prediction_sha256':sha(output/'gemini-predictions.json'),
        'scope':'New independent16-family site-label diversity pilot after a disclosed unsuccessful32-family pilot; not examiner calibration or universal superiority'}
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'event':'fresh_scale_comparison_completed','candidate_mae':ma['selection_mae'],
        'gemini_mae':mb['selection_mae'],'clear_win':passed,'deployment_eligible':result['deployment_quality_eligible']}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='runtime/ms3/writing9-scale-20261103')
    p.add_argument('--stage',choices=['head-init','freeze','predict','compare'],required=True)
    args=p.parse_args();root=Path(args.root)
    {'head-init':head_init,'freeze':freeze,'predict':predict,'compare':compare}[args.stage](root)


if __name__=='__main__':main()
