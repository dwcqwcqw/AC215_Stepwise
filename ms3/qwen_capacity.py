"""Conditional local 2B capacity pilot; keeps the previous frozen scoring source untouched."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

from . import qwen_numeric as numeric
from .validation import records_digest,wandb_metrics

MODEL='Qwen/Qwen3.5-2B'
REVISION='15852e8c16360a2fea060d615a32b45270f8a8fc'
WEIGHT_BYTES=4548221488
DATA=Path('runtime/ms3/writing9-diverse-20261102/data')
SCALE=Path('runtime/ms3/writing9-scale-20261103')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trigger(scale=SCALE):
    completion=json.loads((scale/'local-completion.json').read_text())
    if completion['status']!='completed':raise ValueError('Finish the registered scale control first')
    if completion['development_spend_screen_passed'] and completion['selected']['actual_finetune']:
        raise ValueError('Do not add a capacity pilot after the scale candidate passed its screen')
    if (scale/'comparison/candidate-predictions.json').exists():
        raise ValueError('Capacity pilot requires the fresh16still unpredicted')
    return completion


def adaptation_screen(metrics,previous):
    from .qwen_evaluate import eligible
    from .data import CRITERIA
    regressions={c:metrics['by_criterion'][c]['mae']-previous['by_criterion'][c]['mae'] for c in CRITERIA}
    gain=previous['selection_mae']-metrics['selection_mae']
    return {'passed':eligible(metrics) and gain>=.03 and max(regressions.values())<=.1,
        'development_gain_vs_scale':gain,'criterion_regressions':regressions,
        'minimum_gain':.03,'maximum_regression':.1}


def require_adaptation_screen(root):
    scale=json.loads((SCALE/'local-completion.json').read_text())
    previous=json.loads((SCALE/'comparison/development-diagnostics.json').read_text())[scale['selected']['name']]['validation']
    receipt=json.loads((root/'frozen-1024/receipt.json').read_text())
    if (receipt['model']!=MODEL or receipt['revision']!=REVISION
        or receipt['capacity_wrapper_sha256']!=sha(__file__)):
        raise ValueError('Capacity frozen-head receipt differs from this registered model/source')
    result=adaptation_screen(receipt['validation'],previous)
    (root/'adapter-development-screen.json').write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise ValueError('Capacity development screen failed; do not add an adapter trial')


def plan(root):
    trigger()
    rows=numeric.check_rows(DATA,'train-pilot');dev=numeric.check_rows(DATA,'validation')
    if len(rows)!=1024 or len(dev)!=256:raise ValueError('Preserve the registered1024/256 capacity data')
    target=root/'capacity-plan.json'
    if target.exists():
        result=json.loads(target.read_text())
        if result['scale_freeze_sha256']!=sha(SCALE/'comparison/candidate-freeze.json'):
            raise ValueError('Scale trigger changed')
        if result['wrapper_sha256']!=sha(__file__):raise ValueError('Registered capacity wrapper changed')
        if result['fresh_rows_file_sha256']!=sha(SCALE/'comparison-rows.jsonl'):
            raise ValueError('The sealed fresh comparison rows changed')
        if (result['training_records_sha256']!=records_digest(rows)
            or result['development_records_sha256']!=records_digest(dev)):
            raise ValueError('Capacity training/development rows changed')
        return result
    root.mkdir(parents=True,exist_ok=True)
    result={'registered_at_utc':datetime.now(timezone.utc).isoformat(),
        'model':MODEL,'revision':REVISION,'wrapper_sha256':sha(__file__),
        'scale_freeze_sha256':sha(SCALE/'comparison/candidate-freeze.json'),
        'fresh_rows_file_sha256':sha(SCALE/'comparison-rows.jsonl'),
        'training_records':len(rows),'training_records_sha256':records_digest(rows),
        'development_records':len(dev),'development_records_sha256':records_digest(dev),
        'fresh16_predictions_remain_unopened':True,'new_cloud_gpu_or_api_cap_usd':0,
        'feature_recipe':'Same FP32 full-text essay-mean/last-token and train-family3foldCV; new model only, batch1, no old-model feature reuse',
        'adapter_control':'At most one32step rank8 last full-attention q/v trial, adapter2e-4/head1e-5; no selected step0 encoder-fine claim',
        'scope':'Conditional capacity check following unsuccessful scale eligibility; no test-guided data or trait-feature changes',
        'paid_control':'Not authorized by this plan; requires fresh real budget review and independent frozen selection'}
    target.write_text(json.dumps(result,indent=2)+'\n')
    return result


def download(root):
    from huggingface_hub import snapshot_download
    if (root/'download-receipt.json').exists():raise ValueError('Pinned capacity model already downloaded')
    if shutil.disk_usage(root).free<WEIGHT_BYTES+8*1024**3:
        raise ValueError('Retain8GiB local disk headroom after the pinned model download')
    folder=snapshot_download(MODEL,revision=REVISION,token=False,max_workers=2,
        allow_patterns=['*.json','*.txt','*.safetensors','*.jinja'])
    weights=list(Path(folder).glob('*.safetensors'))
    if sum(p.stat().st_size for p in weights)!=WEIGHT_BYTES:raise ValueError('Pinned model weight size differs')
    (root/'download-receipt.json').write_text(json.dumps({'status':'completed','model':MODEL,'revision':REVISION,
        'weights_bytes':WEIGHT_BYTES,'weight_sha256':{p.name:sha(p) for p in weights},
        'new_cloud_or_api_spend_usd':0},indent=2)+'\n')


def probe(root):
    import numpy as np
    if (root/'probe.json').exists():raise ValueError('Do not repeat the completed capacity probe')
    rows=numeric.check_rows(DATA,'train-pilot')
    ordered=sorted(rows,key=lambda r:(len(r['essay']),r['id']))
    cases=ordered[:4]+ordered[-4:]
    tokenizer,base=numeric.load_base('mps')
    started=time.monotonic();values=numeric.extract(base,tokenizer,cases,'mps',batch_size=1)
    elapsed=time.monotonic()-started
    if values.shape!=(8,4096) or not np.isfinite(values).all():raise ValueError('Invalid2B numeric feature probe')
    result={'status':'completed','resource_screen_passed':elapsed<=90,'model':MODEL,'revision':REVISION,'records':8,
        'feature_width':4096,'elapsed_seconds':elapsed,'only_training_rows':True,
        'full_input_no_truncation':True,'new_cloud_gpu_or_api_spend_usd':0}
    (root/'probe.json').write_text(json.dumps(result,indent=2)+'\n')
    if elapsed>90:raise ValueError('Capacity probe too slow for the bounded local pilot')
    print(json.dumps({'event':'capacity_probe_completed',**result}),flush=True)


def head_init(root):
    import joblib
    import numpy as np
    from .qwen_head_init import combine
    from .local_baseline import rounded
    original=root/'frozen-1024';out=root/'selected-head-1024';out.mkdir(exist_ok=False)
    receipt=json.loads((original/'receipt.json').read_text())
    if receipt['model']!=MODEL or receipt['revision']!=REVISION:raise ValueError('Wrong capacity warm-start model')
    heads=joblib.load(original/'models.joblib');head=combine(heads['heads'],heads['selected'])
    values=np.load(original/'features.npy')[receipt['training_essays']:]
    expected=np.column_stack([heads['heads'][a].predict(values)[:,i] for i,a in enumerate(heads['selected'])])
    actual=head.predict(values);difference=float(np.abs(expected-actual).max())
    if difference>1e-5 or not np.array_equal(rounded(expected),rounded(actual)):
        raise ValueError('Combined2B head differs from its training-CV selected heads')
    joblib.dump(head,out/'head.joblib');(out/'features.npy').symlink_to('../frozen-1024/features.npy')
    receipt.update(parent_receipt_sha256=sha(original/'receipt.json'),head_combination_maximum_difference=difference)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


def train(root,stage):
    import wandb
    registered=plan(root)
    output=root/('frozen-1024' if stage=='features' else 'finetune-1024');output.mkdir(exist_ok=False)
    run=wandb.init(project='stepwise-ms3',entity='bel472-kkr',mode='offline',dir=str(output),
        name='qwen35-2b-'+stage,group='ms3-writing9-capacity-20261103',config=registered,
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com',disable_git=True))
    original=numeric.summarize
    def monitored(rows,predictions):
        if len(rows)!=256 or records_digest(rows)!=registered['development_records_sha256']:
            raise ValueError('Capacity monitor may read only registered development records')
        metrics=original(rows,predictions)
        wandb.log(wandb_metrics(metrics,prefix='development_full'),commit=False)
        with (output/'development-checkpoints.jsonl').open('a') as stream:
            stream.write(json.dumps(metrics,allow_nan=False)+'\n')
        return metrics
    numeric.summarize=monitored
    args=argparse.Namespace(data=str(DATA),train_split='train-pilot',device='mps',allow_download=False,
        batch_size=1,frozen=str(root/'selected-head-1024'),max_steps=32,timeout_seconds=1800,
        adapter_lr=.0002,head_lr=.00001)
    try:
        result=numeric.feature_stage(args,output) if stage=='features' else numeric.finetune_stage(args,output)
        if (result['model']!=MODEL or result['revision']!=REVISION
            or result['training_records_sha256']!=registered['training_records_sha256']
            or result['validation_records_sha256']!=registered['development_records_sha256']):
            raise ValueError('Capacity training receipt differs from the locked model/data')
        result.update(wandb_offline_id=run.id,capacity_wrapper_sha256=sha(__file__))
        (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        run.summary.update({'status':'completed','development_mae':result['validation']['selection_mae'] if stage=='features' else result['best']['mae']})
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__})+'\n')
        run.finish(exit_code=1);raise
    finally:numeric.summarize=original
    run.finish()
    print(json.dumps({'event':'capacity_'+stage+'_completed'}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['download','probe','features','head-init','finetune'],required=True)
    parser.add_argument('--root',default='runtime/ms3/writing9-capacity-20261103')
    args=parser.parse_args();root=Path(args.root)
    plan(root)
    # These globals are changed only in this fresh process, never in the prior
    # source file or in the other running model's interpreter.
    numeric.MODEL,numeric.REVISION=MODEL,REVISION
    if args.stage=='download':download(root)
    elif args.stage=='probe':probe(root)
    elif args.stage=='head-init':
        require_adaptation_screen(root);head_init(root)
    else:
        proof=json.loads((root/'probe.json').read_text())
        if proof['model']!=MODEL or proof['revision']!=REVISION or proof['elapsed_seconds']>90:
            raise ValueError('Pass the registered local2B resource probe before training')
        if args.stage=='finetune':require_adaptation_screen(root)
        train(root,args.stage)


if __name__=='__main__':main()
