"""New data-scale round with immutable cached features; leaves prior inference source untouched."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from . import qwen_numeric as numeric
from .validation import records_digest,wandb_metrics
from .writing9_diverse import load_rows


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_cache(data,folder):
    import numpy as np
    receipt=json.loads((folder/'receipt.json').read_text())
    training=numeric.check_rows(data,'train-pilot');validation=numeric.check_rows(data,'validation')
    if receipt['model']!=numeric.MODEL or receipt['revision']!=numeric.REVISION or receipt['precision']!='float32':
        raise ValueError('Original Qwen feature cache has a different base/precision')
    if receipt['training_records_sha256']!=records_digest(training) or receipt['validation_records_sha256']!=records_digest(validation):
        raise ValueError('Original cached records changed')
    values=np.load(folder/'features.npy')
    if values.shape!=(len(training)+len(validation),2048) or not np.isfinite(values).all():raise ValueError('Incomplete original feature cache')
    return {row['id']:(records_digest([row]),value) for row,value in zip(training+validation,values)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['probe','features'],required=True)
    p.add_argument('--root',default='runtime/ms3/writing9-scale-20261103')
    p.add_argument('--data',default='runtime/ms3/writing9-diverse-20261102/data')
    p.add_argument('--feature-cache',default='runtime/ms3/writing9-diverse-20261102/qwen-numeric-1024')
    p.add_argument('--batch-size',type=int,choices=[1,2],default=2)
    args=p.parse_args()
    import numpy as np
    import wandb
    root=Path(args.root);data=Path(args.data);cache_folder=Path(args.feature_cache)
    plan=json.loads((root/'scale-plan.json').read_text())
    if records_digest(numeric.check_rows(data,'train'))!=plan['training_records_sha256']:raise ValueError('Scale training data changed')
    cached=original_cache(data,cache_folder)
    if args.stage=='probe':
        from .qwen_head_init import combine
        import joblib
        rows=numeric.check_rows(data,'train-pilot')[:8]
        tokenizer,model=numeric.load_base('mps')
        started=time.monotonic();values=numeric.extract(model,tokenizer,rows,'mps',args.batch_size)
        expected=np.stack([cached[r['id']][1] for r in rows])
        difference=float(np.abs(values-expected).max())
        heads=joblib.load(cache_folder/'models.joblib');head=combine(heads['heads'],heads['selected'])
        from .local_baseline import rounded
        grid_match=bool(np.array_equal(rounded(head.predict(values)),rounded(head.predict(expected))))
        result={'records':8,'batch_size':args.batch_size,'maximum_feature_difference':difference,
            'all_old_head_grid_predictions_exact':grid_match,'elapsed_seconds':time.monotonic()-started,
            'source_sha256':sha(__file__),'new_cloud_spend_usd':0}
        (root/'batch-probe.json').write_text(json.dumps(result,indent=2)+'\n')
        if difference>1e-4 or not grid_match:raise ValueError('New batched inference differs from verified original feature cache')
        print(json.dumps({'event':'qwen_scale_probe_completed',**result}),flush=True)
        return
    probe=json.loads((root/'batch-probe.json').read_text())
    if probe['batch_size']!=args.batch_size or not probe['all_old_head_grid_predictions_exact'] or probe['maximum_feature_difference']>1e-4:
        raise ValueError('Pass the fixed-bucket batch/cache compatibility probe first')
    output=root/'frozen-4096';output.mkdir(exist_ok=False)
    chunks=root/'feature-cache';chunks.mkdir(exist_ok=True)
    raw_extract=numeric.extract
    counts={'original_cache_records':0,'persisted_chunk_records':0,'new_records':0}
    def cached_extract(model,tokenizer,rows,device,batch_size):
        available=dict(cached)
        for meta_path in sorted(chunks.glob('*.json')):
            meta=json.loads(meta_path.read_text());values_path=meta_path.with_suffix('.npy')
            if meta['model']!=numeric.MODEL or meta['revision']!=numeric.REVISION or sha(values_path)!=meta['values_sha256']:
                raise ValueError('Partial cache/model checksum mismatch')
            values=np.load(values_path)
            if values.shape!=(len(meta['records']),2048) or not np.isfinite(values).all():raise ValueError('Invalid cached chunk')
            for record,value in zip(meta['records'],values):
                if record['id'] in available and available[record['id']][0]!=record['digest']:raise ValueError('Conflicting cached record')
                available[record['id']]=(record['digest'],value)
        counts['original_cache_records']=sum(r['id'] in cached and cached[r['id']][0]==records_digest([r]) for r in rows)
        counts['persisted_chunk_records']=sum(r['id'] in available and r['id'] not in cached and available[r['id']][0]==records_digest([r]) for r in rows)
        missing=[r for r in rows if r['id'] not in available or available[r['id']][0]!=records_digest([r])]
        # Order only by input token length and ID; no output/score-driven scheduling.
        missing.sort(key=lambda r:(len(tokenizer(numeric.score_text(r)[0])['input_ids']),r['id']))
        wandb.config.update({'feature_cache_reused':counts['original_cache_records'],
            'partial_cache_reused':counts['persisted_chunk_records'],'new_feature_records':len(missing),
            'scale_wrapper_sha256':sha(__file__)})
        for start in range(0,len(missing),128):
            block=missing[start:start+128];values=raw_extract(model,tokenizer,block,device,batch_size)
            ident=records_digest(block);dest=chunks/(ident+'.npy');temp=chunks/(ident+'.npy.tmp')
            with temp.open('wb') as f:np.save(f,values)
            temp.replace(dest)
            metadata={'model':numeric.MODEL,'revision':numeric.REVISION,'values_sha256':sha(dest),
                'records':[{'id':r['id'],'digest':records_digest([r])} for r in block]}
            (chunks/(ident+'.json')).write_text(json.dumps(metadata,indent=2)+'\n')
            available.update({r['id']:(records_digest([r]),v) for r,v in zip(block,values)})
            counts['new_records']+=len(block)
            print(json.dumps({'event':'qwen_scale_cached_features','new_completed':counts['new_records'],
                'new_total':len(missing),'reused':counts['original_cache_records']}),flush=True)
        return np.stack([available[r['id']][1] for r in rows])
    numeric.extract=cached_extract
    run=wandb.init(project='stepwise-ms3',entity='bel472-kkr',mode='offline',dir=str(output),
        name='qwen-numeric-frozen-head-4096',group='ms3-writing9-scale-20261103',
        config={'model':numeric.MODEL,'revision':numeric.REVISION,'training_records':4096,
                'selection':'Training/development only; fresh16test unopened','new_gpu_cloud_spend_usd':0},
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com',disable_git=True))
    try:
        namespace=argparse.Namespace(data=str(data),train_split='train',device='mps',allow_download=False,batch_size=args.batch_size)
        result=numeric.feature_stage(namespace,output)
        result.update(wandb_offline_id=run.id,scale_wrapper_sha256=sha(__file__),feature_cache_accounting=counts)
        (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        run.summary.update(wandb_metrics(result['validation'],prefix='development'))
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__})+'\n')
        run.finish(exit_code=1);raise
    finally:numeric.extract=raw_extract
    run.finish()
    print(json.dumps({'event':'qwen_scale_features_completed','development_mae':result['validation']['selection_mae'],'counts':counts}),flush=True)


if __name__=='__main__':main()
