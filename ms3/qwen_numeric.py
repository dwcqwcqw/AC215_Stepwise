"""Target-blind four-head Qwen scoring; no score-token generation or silent truncation."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

from .data import CRITERIA
from .local_baseline import rounded
from .validation import records_digest, summarize
from .writing9_diverse import load_rows

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
MAX_LENGTH = 2048


def score_text(row):
    # Deliberately select only question and essay, including for generated essays.
    prefix = 'Question:\n' + row['prompt'] + '\n\nEssay:\n'
    return prefix + row['essay'], len(prefix)


def batch_inputs(tokenizer, rows, device):
    import torch
    texts, boundaries = zip(*(score_text(r) for r in rows))
    widths=[len(ids) for ids in tokenizer(list(texts),padding=False,truncation=False)['input_ids']]
    if max(widths)>MAX_LENGTH:raise ValueError('Qwen input exceeds registered context; full text required')
    bucket=next(n for n in (256,512,768,1024,1536,2048) if n>=max(widths))
    encoded = tokenizer(list(texts), padding='max_length',max_length=bucket,truncation=False,
                        return_offsets_mapping=True, return_tensors='pt')
    if encoded['input_ids'].shape[1] > MAX_LENGTH:
        raise ValueError('Qwen input exceeds registered context; full text required')
    offsets = encoded.pop('offset_mapping')
    masks = torch.tensor([[(end > start and end > boundary) for start, end in values.tolist()]
                          for boundary, values in zip(boundaries, offsets)], device=device)
    if not masks.sum(1).gt(0).all():
        raise ValueError('Empty essay token mask')
    return encoded.to(device), masks


def pooled_features(model, batch, essay_mask):
    # Peft injects adapters into this same text model; skip the unused vocabulary head.
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    hidden = base.model(**batch, use_cache=False).last_hidden_state.float()
    mean = (hidden * essay_mask[:, :, None]).sum(1) / essay_mask.sum(1)[:, None]
    last_index = torch_last_index(batch['attention_mask'])
    import torch
    last = hidden[torch.arange(len(hidden), device=hidden.device), last_index]
    return torch.cat((mean, last), dim=1)


def torch_last_index(mask):
    import torch
    return (torch.arange(mask.shape[1], device=mask.device)[None, :] * mask).max(1).values


def load_base(device, allow_download=False):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    torch.set_num_threads(2)
    if device == 'mps':
        torch.mps.set_per_process_memory_fraction(.60)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=not allow_download)
    tokenizer.padding_side = 'right'
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL, revision=REVISION,
        dtype=torch.float32, attn_implementation='eager', local_files_only=not allow_download)
    model.requires_grad_(False)
    return tokenizer, model.to(device).eval()


def check_rows(data, split):
    audit = json.loads((data/'audit.json').read_text())
    rows = load_rows(data/(split+'.jsonl'))
    if records_digest(rows) != audit['splits'][split]['records_sha256']:
        raise ValueError('Registered Qwen dataset changed')
    return rows


def extract(model, tokenizer, rows, device, batch_size=1):
    import numpy as np
    import torch
    values = []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch, mask = batch_inputs(tokenizer, rows[start:start+batch_size], device)
            value = pooled_features(model, batch, mask).detach().cpu().numpy()
            if not np.isfinite(value).all():
                raise ValueError('Qwen feature contains nonfinite values')
            values.extend(value)
            if (start+batch_size) % 32 == 0 or start+batch_size >= len(rows):
                print(json.dumps({'event':'qwen_features','completed':min(start+batch_size,len(rows)),
                    'total':len(rows),'seconds':time.monotonic()-started}), flush=True)
    return np.stack(values)


def feature_stage(args, output):
    import joblib
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    data = Path(args.data)
    training, validation = check_rows(data, args.train_split), check_rows(data, 'validation')
    if {r['family'] for r in training} & {r['family'] for r in validation}:
        raise ValueError('Qwen train/development families overlap')
    tokenizer, model = load_base(args.device, args.allow_download)
    rows = training+validation
    lengths = [len(tokenizer(score_text(r)[0])['input_ids']) for r in rows]
    if max(lengths) > MAX_LENGTH:
        raise ValueError('Registered Qwen rows exceed context; do not silently drop samples')
    config = {'model':MODEL,'revision':REVISION,'training_records_sha256':records_digest(training),
        'validation_records_sha256':records_digest(validation),'training_essays':len(training),
        'validation_essays':len(validation),'maximum_tokens':max(lengths),'precision':'float32',
        'pooling':'essay_mean_and_last_nonpadding_token','input_fields':['prompt','essay'],
        'target_blind':True,'encoder_frozen':True,'selection':'train-family 3-fold CV ridge100/1000/10000',
        'label_scope':'Writing9 site scores; not examiner human gold',
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    features = extract(model, tokenizer, rows, args.device, args.batch_size)
    np.save(output/'features.npy', features)
    del model
    x, z = features[:len(training)], features[len(training):]
    y = np.array([[r['labels'][c] for c in CRITERIA] for r in training])
    groups = [r['family'] for r in training]
    names = [100,1000,10000]
    oof = {a:np.full_like(y,np.nan) for a in names}
    def build(alpha):
        return make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='lsqr',tol=1e-5,max_iter=500))
    for t,v in GroupKFold(3).split(x,groups=groups):
        for a in names:oof[a][v]=build(a).fit(x[t],y[t]).predict(x[v])
    if not all(np.isfinite(v).all() for v in oof.values()):raise ValueError('Incomplete Qwen OOF')
    errors={a:np.abs(rounded(v)-y).mean(axis=0) for a,v in oof.items()}
    selected=[min(names,key=lambda a:(errors[a][i],names.index(a))) for i in range(4)]
    heads={a:build(a).fit(x,y) for a in names}
    # Single ridge is the explicit warm start for adapter tuning.
    warm=min(names,key=lambda a:(float(errors[a].mean()),names.index(a)))
    predictions=rounded(np.column_stack([heads[a].predict(z)[:,i] for i,a in enumerate(selected)]))
    metrics=summarize(validation,[dict(zip(CRITERIA,v.tolist())) for v in predictions])
    joblib.dump({'heads':heads,'selected':selected,'warm_alpha':warm},output/'models.joblib')
    joblib.dump(heads[warm],output/'head.joblib')
    np.savez(output/'training-oof.npz',**{str(a):v for a,v in oof.items()})
    receipt={'status':'completed',**config,'selected_heads':dict(zip(CRITERIA,selected)),
        'warm_alpha':warm,'validation':metrics,'test_evaluated':False}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def build_numeric_scorer(base, estimator):
    import torch
    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base=base
            scaler=estimator.named_steps['standardscaler']
            ridge=estimator.named_steps['ridge']
            self.register_buffer('feature_mean',torch.tensor(scaler.mean_,dtype=torch.float32))
            self.register_buffer('feature_scale',torch.tensor(scaler.scale_,dtype=torch.float32))
            self.head=torch.nn.Linear(len(scaler.mean_),4)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor(ridge.coef_))
                self.head.bias.copy_(torch.tensor(ridge.intercept_))
        def forward(self,batch,mask):
            features=pooled_features(self.base,batch,mask)
            return self.head((features-self.feature_mean)/self.feature_scale)
    return Scorer()


def finetune_stage(args,output):
    import joblib
    import numpy as np
    import torch
    from peft import LoraConfig,get_peft_model
    from safetensors.torch import save_file,load_file
    from transformers import set_seed
    set_seed(215)
    started=time.monotonic()
    training=check_rows(Path(args.data),args.train_split)
    validation=check_rows(Path(args.data),'validation')
    frozen=Path(args.frozen)
    receipt=json.loads((frozen/'receipt.json').read_text())
    if receipt['training_records_sha256']!=records_digest(training) or receipt['validation_records_sha256']!=records_digest(validation):
        raise ValueError('Warm-start data differs')
    tokenizer,base=load_base(args.device,args.allow_download)
    layers=base.model.layers
    last_full=max(i for i,layer in enumerate(layers) if hasattr(layer,'self_attn'))
    target_regex=rf'.*\.layers\.{last_full}\.self_attn\.(q_proj|v_proj)$'
    base=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,
        target_modules=target_regex,task_type='CAUSAL_LM'))
    scorer=build_numeric_scorer(base,joblib.load(frozen/'head.joblib')).to(args.device)
    before={n:p.detach().cpu().clone() for n,p in scorer.named_parameters() if p.requires_grad}
    frozen_probe={n:hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
        for n,p in list(scorer.named_parameters())[:4] if not p.requires_grad}
    optimizer=torch.optim.AdamW([{'params':[p for p in base.parameters() if p.requires_grad],'lr':args.adapter_lr},
                                 {'params':scorer.head.parameters(),'lr':args.head_lr}],weight_decay=.01)
    history=[]; best=None; bad=0
    def evaluate(step):
        nonlocal best,bad
        scorer.eval();values=[]
        with torch.inference_mode():
            for row in validation:
                batch,mask=batch_inputs(tokenizer,[row],args.device)
                values.append(scorer(batch,mask).detach().cpu().numpy()[0])
        values=np.stack(values)
        predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded(values)]
        metrics=summarize(validation,predictions)
        score=metrics['selection_mae']
        history.append({'step':step,'mae':score})
        import wandb
        wandb.log({'step':step,'development/mae':score})
        if best is None or score<best['mae']:
            best={'step':step,'mae':score};bad=0
            base.save_pretrained(output/'adapter',safe_serialization=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in scorer.state_dict().items()
                if not k.startswith('base.')},str(output/'head.safetensors'))
            np.save(output/'best-validation-raw.npy',values)
        else:bad+=1
        print(json.dumps({'event':'qwen_numeric_validation','step':step,'mae':score,'best':best}),flush=True)
        return values,metrics
    initial,initial_metrics=evaluate(0)
    expected=joblib.load(frozen/'head.joblib').predict(np.load(frozen/'features.npy')[len(training):])
    error=float(np.abs(initial-expected).max())
    if error>2e-4:raise ValueError('Numeric warm start differs from frozen Qwen features')
    rng=random.Random(215);indices=list(range(len(training)));rng.shuffle(indices)
    cursor=0;actual=0
    for step in range(1,args.max_steps+1):
        if time.monotonic()-started>args.timeout_seconds:break
        scorer.train();optimizer.zero_grad(set_to_none=True)
        losses=[]
        for _ in range(8):
            if cursor==len(indices):rng.shuffle(indices);cursor=0
            row=training[indices[cursor]];cursor+=1
            batch,mask=batch_inputs(tokenizer,[row],args.device)
            target=torch.tensor([[row['labels'][c] for c in CRITERIA]],device=args.device)
            loss=torch.nn.functional.smooth_l1_loss(scorer(batch,mask),target)
            if not torch.isfinite(loss):raise ValueError('Nonfinite Qwen training loss')
            (loss/8).backward();losses.append(float(loss.detach()))
        norm=torch.nn.utils.clip_grad_norm_([p for p in scorer.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
        optimizer.step();actual=step
        import wandb
        wandb.log({'step':step,'training/loss':sum(losses)/len(losses),'training/gradient_norm':float(norm)})
        print(json.dumps({'event':'qwen_numeric_step','step':step,'loss':sum(losses)/len(losses),'gradient_norm':float(norm)}),flush=True)
        if step%16==0 or step==args.max_steps:
            evaluate(step)
            if bad>=2:break
    changed=[n for n,p in scorer.named_parameters() if n in before and not torch.equal(p.detach().cpu(),before[n])]
    frozen_ok=all(hashlib.sha256(dict(scorer.named_parameters())[n].detach().cpu().numpy().tobytes()).hexdigest()==digest
                  for n,digest in frozen_probe.items())
    if not changed or not frozen_ok:raise ValueError('Qwen trainable/frozen parameter proof failed')
    # Reload the exact selected adapter/head before eligibility.
    from peft import set_peft_model_state_dict
    adapter=load_file(str(output/'adapter'/'adapter_model.safetensors'))
    set_peft_model_state_dict(base,adapter)
    scorer.load_state_dict(load_file(str(output/'head.safetensors')),strict=False)
    scorer.eval();reloaded=[]
    with torch.inference_mode():
        for row in validation[:4]:
            batch,mask=batch_inputs(tokenizer,[row],args.device)
            reloaded.append(scorer(batch,mask).detach().cpu().numpy()[0])
    reload_error=float(np.abs(np.stack(reloaded)-np.load(output/'best-validation-raw.npy')[:4]).max())
    if reload_error>2e-4:raise ValueError('Qwen checkpoint reload differs')
    result={'status':'completed','model':MODEL,'revision':REVISION,'best':best,'actual_steps':actual,
        'history':history,'initial_validation':initial_metrics,'initial_maximum_difference':error,
        'reload_maximum_difference':reload_error,'changed_parameters':changed,'frozen_probes_unchanged':frozen_ok,
        'actual_encoder_finetune_selected':best['step']>0,'target_blind':True,'test_evaluated':False,
        'elapsed_seconds':time.monotonic()-started,'training_records_sha256':records_digest(training),
        'validation_records_sha256':records_digest(validation),'frozen_source':str(frozen),'adapter_scope':'last full-attention block q_proj/v_proj',
        'adapter_target_regex':target_regex,'trainable_parameters':sum(v.numel() for v in before.values()),
        'scorer_format':'qwen-numeric-v1','adapter_learning_rate':args.adapter_lr,'head_learning_rate':args.head_lr,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['probe','features','finetune'],required=True)
    p.add_argument('--data',default='runtime/ms3/writing9-diverse-20261102/data')
    p.add_argument('--train-split',choices=['train-pilot','train'],default='train-pilot')
    p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['mps','cuda','cpu'],default='mps')
    p.add_argument('--allow-download',action='store_true')
    p.add_argument('--frozen')
    p.add_argument('--max-steps',type=int,default=32)
    p.add_argument('--timeout-seconds',type=int,default=1800)
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--adapter-lr',type=float,default=2e-6)
    p.add_argument('--head-lr',type=float,default=1e-5)
    args=p.parse_args()
    if not 1<=args.max_steps<=32 or not 60<=args.timeout_seconds<=1800 or not 1<=args.batch_size<=4:
        raise ValueError('Outside the registered small experiment')
    if not 1e-6<=args.adapter_lr<=2e-4 or not 1e-6<=args.head_lr<=1e-4:
        raise ValueError('Outside the registered learning-rate control envelope')
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    if args.stage=='probe':
        rows=check_rows(Path(args.data),args.train_split)[:4]
        tokenizer,base=load_base(args.device,args.allow_download)
        started=time.monotonic();v=extract(base,tokenizer,rows,args.device,args.batch_size)
        result={'rows':len(rows),'shape':list(v.shape),'elapsed_seconds':time.monotonic()-started,
            'model':MODEL,'revision':REVISION,'target_blind':True}
        (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        import wandb
        run=wandb.init(project='stepwise-ms3',entity='bel472-kkr',mode='offline',dir=str(output),
            name='qwen-numeric-'+args.stage+'-'+args.train_split+('-lr'+format(args.adapter_lr,'.0e') if args.stage=='finetune' else ''),group='ms3-writing9-diverse-qwen-20261102',
            config={'model':MODEL,'revision':REVISION,'stage':args.stage,'target_blind':True,
                    'max_steps':args.max_steps,'adapter_lr':args.adapter_lr,'head_lr':args.head_lr,'warm_source':args.frozen,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            settings=wandb.Settings(base_url='https://api.forge.coreweave.com',disable_git=True))
        try:
            result=feature_stage(args,output) if args.stage=='features' else finetune_stage(args,output)
            result['wandb_offline_id']=run.id
            (output/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
            run.summary.update({'status':'completed','development_mae':result['validation']['selection_mae'] if args.stage=='features' else result['best']['mae'],
                'actual_encoder_finetune_selected':result.get('actual_encoder_finetune_selected',False)})
        except BaseException as error:
            (output/'failure.json').write_text(json.dumps({'error_type':type(error).__name__})+'\n')
            run.finish(exit_code=1)
            raise
        run.finish()
    print(json.dumps({'event':'qwen_numeric_completed',**result}),flush=True)


if __name__=='__main__':main()
