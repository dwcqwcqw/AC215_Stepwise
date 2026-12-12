"""Local frozen general-encoder baseline, fitted with training-family CV only."""
import argparse
import json
from pathlib import Path
import time

from .data import CRITERIA
from .local_baseline import rounded
from .optimize import frozen_data
from .validation import records_digest,summarize

MODEL='answerdotai/ModernBERT-base'
REVISION='8949b909ec900327062f0ebf497f51aef5e6f0c8'


def extract(model,tokenizer,rows,device,batch_size=2):
    import numpy as np
    import torch
    values=[]
    for start in range(0,len(rows),batch_size):
        group=rows[start:start+batch_size]
        inputs=tokenizer([r['prompt'] for r in group],[r['essay'] for r in group],
            padding=True,truncation=False,return_tensors='pt')
        if inputs['input_ids'].shape[1]>1536:
            raise ValueError('Encoder record exceeds fixed context; no silent truncation')
        essay_mask=torch.tensor([[int(s==1) for s in inputs.sequence_ids(i)] for i in range(len(group))],device=device)
        if not essay_mask.sum(1).gt(0).all():
            raise ValueError('Empty essay-token mask')
        with torch.inference_mode():
            hidden=model(**inputs.to(device)).last_hidden_state
            pooled=(hidden*essay_mask[:,:,None]).sum(1)/essay_mask.sum(1)[:,None]
        values.append(pooled.detach().cpu().numpy())
        if (start+len(group))%32==0 or start+len(group)==len(rows):
            print(json.dumps({'event':'encoder_features','completed':start+len(group),'total':len(rows)}),flush=True)
    return np.concatenate(values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',choices=['mps','cpu'],default='mps')
    args=parser.parse_args()
    import numpy as np
    import torch
    from transformers import AutoConfig,AutoModel,AutoTokenizer
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    import joblib

    started=time.monotonic()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    _,training,validation,_=frozen_data('runtime/ms3/subset-data',json.load(open('ms3/finetune-4b.json')))
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    config=AutoConfig.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    config.reference_compile=False
    torch.set_num_threads(2)
    if args.device=='mps':torch.mps.set_per_process_memory_fraction(.55)
    model=AutoModel.from_pretrained(MODEL,revision=REVISION,config=config,
        torch_dtype=torch.float32,attn_implementation='eager',local_files_only=True).to(args.device).eval()
    model.requires_grad_(False)
    print(json.dumps({'event':'encoder_loaded','model':MODEL,'revision':REVISION,'device':args.device}),flush=True)
    features=extract(model,tokenizer,training+validation,args.device)
    np.save(output/'features.npy',features)
    x=features[:len(training)]
    y=np.array([[r['labels'][c] for c in CRITERIA] for r in training])
    groups=[r['family'] for r in training]
    alphas=(10.,100.,1000.)
    oof={alpha:np.full_like(y,np.nan) for alpha in alphas}
    for fold,(a,b) in enumerate(GroupKFold(3).split(x,groups=groups)):
        for alpha in alphas:
            estimator=make_pipeline(StandardScaler(),Ridge(alpha=alpha,solver='lsqr',max_iter=500,tol=1e-5))
            estimator.fit(x[a],y[a])
            oof[alpha][b]=estimator.predict(x[b])
    scores={a:float(np.abs(rounded(v)-y).mean()) for a,v in oof.items()}
    best=min(alphas,key=lambda a:(scores[a],-a))
    estimator=make_pipeline(StandardScaler(),Ridge(alpha=best,solver='lsqr',max_iter=500,tol=1e-5)).fit(x,y)
    joblib.dump(estimator,output/'head.joblib')
    predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded(estimator.predict(features[len(training):]))]
    history=[{'id':r['id'],'reference':r['labels'],'prediction':p} for r,p in zip(validation,predictions)]
    (output/'validation-predictions.json').write_text(json.dumps(history,indent=2)+'\n')
    metrics=summarize(validation,predictions)
    receipt={'status':'completed','model':MODEL,'revision':REVISION,'encoder_frozen':True,
        'pooling':'Mean over essay tokens; question contextualizes essay through attention',
        'training_records_sha256':records_digest(training),'validation_records_sha256':records_digest(validation),
        'training_records':len(training),'validation_records':len(validation),'alpha':best,'train_family_cv_mae':scores,
        'hyperparameters_selected_on':'Training-family 3-fold CV only','validation':metrics,
        'elapsed_seconds':time.monotonic()-started,'device':args.device,'new_cloud_spend_usd':0,
        'new_paid_api_calls':0,'test_evaluated':False,'third_party_ielts_finetuned_weights_used':False,
        'scope':'Local frozen general encoder/head baseline on site labels, not a fine-tuned encoder or examiner accuracy'}
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'event':'encoder_probe_completed','validation_mae':metrics['selection_mae'],'cv':scores}),flush=True)


if __name__=='__main__':main()
