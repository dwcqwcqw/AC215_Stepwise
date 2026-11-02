"""Bounded local numeric scoring fine-tune, initialized from a frozen encoder head."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from .data import CRITERIA
from .encoder_probe import MODEL, REVISION
from .local_baseline import rounded
from .optimize import frozen_data
from .validation import records_digest, summarize
from .criterion_scoring import diagnostics


def batch_inputs(tokenizer,rows,device):
    import torch
    questions=[r['prompt'] for r in rows]
    essays=[r['essay'] for r in rows]
    lengths=tokenizer(questions,essays,padding=False,truncation=False)['input_ids']
    width=max(map(len,lengths))
    if width>1536:
        raise ValueError('Encoder record exceeds context; do not silently truncate')
    bucket=next(n for n in (256,512,768,1024,1536) if n>=width)
    batch=tokenizer(questions,essays,padding='max_length',max_length=bucket,
        truncation=False,return_tensors='pt')
    essay_mask=torch.tensor([[int(s==1) for s in batch.sequence_ids(i)] for i in range(len(rows))],device=device)
    if not essay_mask.sum(1).gt(0).all():
        raise ValueError('Empty essay-token mask')
    return batch.to(device),essay_mask


def build_scorer(encoder,estimator):
    import torch
    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder=encoder
            scaler=estimator.named_steps['standardscaler']
            ridge=estimator.named_steps['ridge']
            self.register_buffer('feature_mean',torch.tensor(scaler.mean_,dtype=torch.float32))
            self.register_buffer('feature_scale',torch.tensor(scaler.scale_,dtype=torch.float32))
            self.head=torch.nn.Linear(len(scaler.mean_),4)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor(ridge.coef_))
                self.head.bias.copy_(torch.tensor(ridge.intercept_))

        def forward(self,batch,essay_mask):
            hidden=self.encoder(**batch).last_hidden_state
            pooled=(hidden*essay_mask[:,:,None]).sum(1)/essay_mask.sum(1)[:,None]
            return self.head((pooled-self.feature_mean)/self.feature_scale)
    return Scorer()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',choices=['mps','cpu','cuda'],default='mps')
    parser.add_argument('--max-steps',type=int,default=128)
    parser.add_argument('--timeout-seconds',type=int,default=1800)
    parser.add_argument('--microbatch-size',type=int,choices=[1,2],default=1)
    parser.add_argument('--run-name',default='stepwise-ms3-encoder-local-20261102-r3')
    parser.add_argument('--attention',choices=['eager','sdpa'],default='eager')
    parser.add_argument('--registered-data', help='New immutable data folder; defaults to historical experiment')
    parser.add_argument('--train-split', choices=['train-pilot','train'], default='train-pilot')
    parser.add_argument('--tune-last-layers', type=int, default=0, help='0 preserves historical full-encoder tuning')
    parser.add_argument('--numeric-loss', choices=['mse','smooth_l1'], default='mse')
    parser.add_argument('--encoder-lr', type=float, default=1e-5)
    parser.add_argument('--head-lr', type=float, default=1e-4)
    parser.add_argument('--wandb-group', default='ms3-encoder-local-20261102')
    args=parser.parse_args()
    if not 1<=args.max_steps<=128 or not 60<=args.timeout_seconds<=1800:
        raise ValueError('Use the registered bounded local experiment envelope')
    import numpy as np
    import torch
    import wandb
    import joblib
    from safetensors.torch import save_file,load_file
    from transformers import AutoConfig,AutoModel,AutoTokenizer,set_seed

    started=time.monotonic()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    frozen=Path(args.frozen)
    frozen_receipt=json.loads((frozen/'receipt.json').read_text())
    if args.registered_data:
        from .writing9_diverse import load_rows
        data=Path(args.registered_data)
        audit=json.loads((data/'audit.json').read_text())
        training=load_rows(data/(args.train_split+'.jsonl'))
        validation=load_rows(data/'validation.jsonl')
        for split,rows in [(args.train_split,training),('validation',validation)]:
            if records_digest(rows)!=audit['splits'][split]['records_sha256']:
                raise ValueError('Registered data changed')
        if {r['family'] for r in training}&{r['family'] for r in validation}:
            raise ValueError('Registered training/development family overlap')
    else:
        _,training,validation,_=frozen_data('runtime/ms3/subset-data',json.load(open('ms3/finetune-4b.json')))
    if not 0<args.encoder_lr<=1e-5 or not 0<args.head_lr<=1e-4 or not 0<=args.tune_last_layers<=4:
        raise ValueError('Learning rate/layer count exceeds bounded experiment')
    if frozen_receipt['training_records_sha256']!=records_digest(training) or frozen_receipt['validation_records_sha256']!=records_digest(validation):
        raise ValueError('The warm-start features/head use different data')
    if not frozen_receipt['encoder_frozen'] or frozen_receipt['model']!=MODEL or frozen_receipt['revision']!=REVISION:
        raise ValueError('Require the pinned general frozen encoder baseline')
    estimator=joblib.load(frozen/'head.joblib')
    config={'model':MODEL,'revision':REVISION,'device':args.device,'precision':'float32',
        'training_records':len(training),'validation_records':len(validation),
        'training_records_sha256':records_digest(training),'validation_records_sha256':records_digest(validation),
        'loss':args.numeric_loss,'four_traits_equally_weighted':True,
        'encoder_learning_rate':args.encoder_lr,'head_learning_rate':args.head_lr,'weight_decay':.01,
        'tune_last_layers':args.tune_last_layers,
        'physical_batch':args.microbatch_size,'accumulation':8//args.microbatch_size,
        'effective_batch':8,'warmup_fraction':.1,'attention':args.attention,
        'padding':'Fixed length buckets; full text retained',
        'max_steps':args.max_steps,'timeout_seconds':args.timeout_seconds,'seed':215,
        'checkpoint_selection':'Development MAE only, no test predictions',
        'label_scope':'Writing9 site labels, not independently rated human gold',
        'new_cloud_spend_usd':0,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    run=wandb.init(project='stepwise-ms3',entity='bel472-kkr',mode='offline',dir=str(output),
        name=args.run_name,group=args.wandb_group,config=config,
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com',disable_git=True))
    set_seed(215)
    torch.set_num_threads(2)
    if args.device=='mps':torch.mps.set_per_process_memory_fraction(.60)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    base_config=AutoConfig.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    base_config.reference_compile=False
    encoder=AutoModel.from_pretrained(MODEL,revision=REVISION,config=base_config,
        torch_dtype=torch.float32,attn_implementation=args.attention,local_files_only=True)
    if args.tune_last_layers:
        encoder.requires_grad_(False)
        for layer in encoder.layers[-args.tune_last_layers:]:layer.requires_grad_(True)
    model=build_scorer(encoder,estimator).to(args.device).eval()
    parameter_before={}
    frozen_probe={}
    if args.tune_last_layers:
        parameter_before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        frozen_probe={n:hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for n,p in list(model.named_parameters())[:4] if not p.requires_grad}
    features=np.load(frozen/'features.npy')
    with torch.inference_mode():
        batch,mask=batch_inputs(tokenizer,training[:2],args.device)
        actual=model(batch,mask).detach().cpu().numpy()
    expected=estimator.predict(features[:2])
    initial_error=float(np.max(np.abs(actual-expected)))
    if not np.isfinite(actual).all() or not np.isfinite(initial_error) or initial_error>2e-4:
        raise ValueError('Neural warm start does not reproduce the fitted frozen head')
    print(json.dumps({'event':'encoder_warm_start_verified','maximum_difference':initial_error}),flush=True)
    medians={c:statistics.median(r['labels'][c] for r in training) for c in CRITERIA}
    median=summarize(validation,[medians]*len(validation))
    history=[]
    best=None
    bad_checks=0

    def evaluate(step):
        nonlocal best,bad_checks
        model.eval()
        values=[]
        for start in range(0,len(validation),2):
            batch,mask=batch_inputs(tokenizer,validation[start:start+2],args.device)
            with torch.inference_mode():values.extend(model(batch,mask).detach().cpu().numpy().tolist())
        predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded(np.array(values))]
        metrics=summarize(validation,predictions)
        diag=diagnostics(validation,predictions)
        eligible=metrics['completion_rate']==1 and all(v['dominant_fraction_valid']<.95 for v in metrics['prediction_distribution'].values())
        eligible &= not (diag['reference_identical_four_traits']/len(validation)<.2 and diag['identical_four_trait_predictions']/len(validation)>.8)
        entry={'step':step,'metrics':metrics,'diagnostics':diag,'eligible':bool(eligible)}
        history.append(entry)
        (output/f'validation-{step}-predictions.json').write_text(json.dumps([
            {'id':r['id'],'reference':r['labels'],'prediction':p,'raw_prediction':dict(zip(CRITERIA,v))}
            for r,p,v in zip(validation,predictions,values)],indent=2)+'\n')
        if eligible and (best is None or metrics['selection_mae']<best['metrics']['selection_mae']):
            best=entry
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(output/'best.safetensors'))
            bad_checks=0
        elif step:
            bad_checks+=1
        (output/'validation-history.json').write_text(json.dumps(history,indent=2)+'\n')
        run.log({'train/global_step':step,'validation/mae':metrics['selection_mae'],
            'validation/equal_four_traits':diag['identical_four_trait_predictions'],
            **{f'validation/{c}/mae':metrics['by_criterion'][c]['mae'] for c in CRITERIA}})
        print(json.dumps({'event':'encoder_validation','step':step,'mae':metrics['selection_mae'],'eligible':bool(eligible)}),flush=True)
        return metrics

    try:
        initial=evaluate(0)
        initial_rows=json.loads((output/'validation-0-predictions.json').read_text())
        initial_raw=np.array([[r['raw_prediction'][c] for c in CRITERIA] for r in initial_rows])
        full_initial_error=float(np.abs(initial_raw-estimator.predict(features[len(training):])).max())
        if not np.isfinite(full_initial_error) or full_initial_error>2e-4:
            raise ValueError('Full neural warm start differs from the frozen-head scores')
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        optimizer=torch.optim.AdamW([
            {'params':[p for p in model.encoder.parameters() if p.requires_grad],'lr':args.encoder_lr},
            {'params':model.head.parameters(),'lr':args.head_lr}],weight_decay=.01)
        warmup=max(1,round(args.max_steps*.1))
        def learning(step):
            return min(1.,(step+1)/warmup)*max(0.,(args.max_steps-step)/max(1,args.max_steps-warmup)) if step>=warmup else (step+1)/warmup
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,learning)
        rng=random.Random(215)
        order=[];cursor=0;losses=[];stop_reason='maximum_steps'
        for step in range(1,args.max_steps+1):
            if time.monotonic()-started>args.timeout_seconds:
                stop_reason='local_time_limit';break
            model.train();optimizer.zero_grad(set_to_none=True);loss_value=0.
            for micro in range(8//args.microbatch_size):
                rows=[]
                for _ in range(args.microbatch_size):
                    if cursor>=len(order):order=list(range(len(training)));rng.shuffle(order);cursor=0
                    rows.append(training[order[cursor]]);cursor+=1
                batch,mask=batch_inputs(tokenizer,rows,args.device)
                targets=torch.tensor([[r['labels'][c] for c in CRITERIA] for r in rows],device=args.device)
                predictions=model(batch,mask)
                loss_function=torch.nn.functional.mse_loss if args.numeric_loss=='mse' else torch.nn.functional.smooth_l1_loss
                loss=loss_function(predictions,targets,reduction='sum')/32
                if not torch.isfinite(loss):raise ValueError('Nonfinite numeric loss')
                loss.backward();loss_value+=float(loss.detach().cpu())
                del loss,predictions,targets,batch,mask
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite encoder gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();scheduler.step();losses.append(loss_value)
            if args.device=='mps':torch.mps.empty_cache()
            if step%4==0:
                run.log({'train/global_step':step,'train/'+args.numeric_loss:loss_value})
                print(json.dumps({'event':'encoder_training','step':step,'loss':loss_value,'loss_type':args.numeric_loss,'elapsed_seconds':time.monotonic()-started}),flush=True)
            if step%16==0 or step==args.max_steps:
                evaluate(step)
                if bad_checks>=2:stop_reason='two_non_improving_checks';break
        if best is None:raise ValueError('No eligible numeric checkpoint')
        if args.tune_last_layers:
            changed=[]
            for name,parameter in model.named_parameters():
                current=parameter.detach().cpu()
                if name in parameter_before and not torch.equal(current,parameter_before[name]):changed.append(name)
                if name in frozen_probe and hashlib.sha256(current.contiguous().numpy().tobytes()).hexdigest()!=frozen_probe[name]:
                    raise ValueError('Frozen encoder parameter changed')
            parameter_check={'attempted_steps':len(losses),'trainable_parameters':sum(v.numel() for v in parameter_before.values()),
                'changed_encoder_tensors':sum(n.startswith('encoder.') for n in changed),
                'changed_head_tensors':sum(n.startswith('head.') for n in changed),
                'frozen_parameter_probes_unchanged':list(frozen_probe),
                'scope':'Last attempted parameters before selected checkpoint reload; a selected step 0 is not a fine-tuning gain'}
            if losses and not parameter_check['changed_encoder_tensors']:
                raise ValueError('No encoder tensor changed during registered partial fine-tuning')
            (output/'parameter-check.json').write_text(json.dumps(parameter_check,indent=2)+'\n')
        model.load_state_dict(load_file(str(output/'best.safetensors')))
        model.eval()
        saved=json.loads((output/f'validation-{best["step"]}-predictions.json').read_text())
        with torch.inference_mode():
            batch,mask=batch_inputs(tokenizer,validation[:2],args.device)
            reloaded=model(batch,mask).detach().cpu().numpy()
        previous=np.array([[r['raw_prediction'][c] for c in CRITERIA] for r in saved[:2]])
        reload_error=float(np.abs(reloaded-previous).max())
        if not np.isfinite(reloaded).all() or not np.isfinite(reload_error) or reload_error>2e-4:
            raise ValueError('Reloaded numeric checkpoint differs')
        receipt={'status':'completed','config':config,'initial':initial,'median':median,'best':best,
            'attempted_steps':len(losses),'losses':losses,'stopping':stop_reason,
            'initial_head_max_difference':initial_error,'full_initial_max_difference':full_initial_error,
            'reload_max_difference':reload_error,
            'beats_frozen_head':best['metrics']['selection_mae']<initial['selection_mae'],
            'beats_median':best['metrics']['selection_mae']<median['selection_mae'],
            'elapsed_seconds':time.monotonic()-started,'test_evaluated':False,'wandb_offline_id':run.id,
            'new_paid_api_calls':0,'new_cloud_spend_usd':0}
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        run.summary.update({'best_step':best['step'],'best_mae':best['metrics']['selection_mae'],
            'stopping':stop_reason,'training_device':args.device})
    except BaseException as error:
        (output/'receipt.json').write_text(json.dumps({'status':'failed','config':config,
            'error_type':type(error).__name__,'test_evaluated':False,
            'attempted_steps':len(losses) if 'losses' in locals() else 0,
            'wandb_offline_id':run.id,'new_paid_api_calls':0,'new_cloud_spend_usd':0},indent=2)+'\n')
        raise
    finally:
        import sys
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__=='__main__':main()
