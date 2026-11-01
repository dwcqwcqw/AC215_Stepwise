"""Training-only CV chooses criterion-wise mixtures of two frozen scoring models."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from .data import CRITERIA
from .local_baseline import make_features,rounded,text_input
from .optimize import frozen_data
from .validation import records_digest,summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--text-model',required=True)
    parser.add_argument('--encoder-model',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    import numpy as np
    import joblib
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    started=time.monotonic()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    text_root=Path(args.text_model);encoder_root=Path(args.encoder_model)
    a=json.loads((text_root/'receipt.json').read_text())
    b=json.loads((encoder_root/'receipt.json').read_text())
    _,training,validation,_=frozen_data('runtime/ms3/subset-data',json.load(open('ms3/finetune-4b.json')))
    if not all(r['training_records_sha256']==records_digest(training) and r['validation_records_sha256']==records_digest(validation) for r in (a,b)):
        raise ValueError('Frozen models and fold data differ')
    texts=np.array([text_input(r) for r in training],dtype=object)
    y=np.array([[r['labels'][c] for c in CRITERIA] for r in training])
    groups=[r['family'] for r in training]
    features=np.load(encoder_root/'features.npy')
    oof_text=np.full_like(y,np.nan);oof_encoder=np.full_like(y,np.nan)
    for fold,(t,v) in enumerate(GroupKFold(3).split(y,groups=groups)):
        vectorizer=make_features()
        x=vectorizer.fit_transform(texts[t]);z=vectorizer.transform(texts[v])
        ridge=Ridge(alpha=a['alpha'],solver='lsqr',max_iter=500,tol=1e-5).fit(x,y[t])
        oof_text[v]=ridge.predict(z)
        model=make_pipeline(StandardScaler(),Ridge(alpha=b['alpha'],solver='lsqr',max_iter=500,tol=1e-5))
        model.fit(features[t],y[t]);oof_encoder[v]=model.predict(features[v])
        print(json.dumps({'event':'stack_training_fold','fold':fold}),flush=True)
    if not np.isfinite(oof_text).all() or not np.isfinite(oof_encoder).all():
        raise ValueError('Incomplete out-of-fold predictions')
    text_cv=float(np.abs(rounded(oof_text)-y).mean())
    encoder_cv=float(np.abs(rounded(oof_encoder)-y).mean())
    if abs(text_cv-a['train_family_cv_mae'][str(float(a['alpha']))])>1e-9 or abs(encoder_cv-b['train_family_cv_mae'][str(float(b['alpha']))])>1e-9:
        raise ValueError('The fixed base-model CV predictions were not reproduced')
    candidates=(0.,.25,.5,.75,1.)
    weights=[];by_criterion={}
    for i,c in enumerate(CRITERIA):
        errors={w:float(np.abs(rounded((1-w)*oof_text[:,i]+w*oof_encoder[:,i])-y[:,i]).mean()) for w in candidates}
        # Endpoint ties prefer a single model; equal endpoints prefer cheap text features.
        best=min(candidates,key=lambda w:(errors[w],int(0<w<1),w))
        weights.append(best);by_criterion[c]={'encoder_weight':best,'training_cv_mae':errors}
    text_model=joblib.load(text_root/'model.joblib')
    encoder_model=joblib.load(encoder_root/'head.joblib')
    text_values=text_model['model'].predict(text_model['features'].transform([text_input(r) for r in validation]))
    encoder_values=encoder_model.predict(features[len(training):])
    w=np.array(weights)
    predictions=[dict(zip(CRITERIA,v.tolist())) for v in rounded((1-w)*text_values+w*encoder_values)]
    (output/'validation-predictions.json').write_text(json.dumps([
        {'id':r['id'],'reference':r['labels'],'prediction':p} for r,p in zip(validation,predictions)],indent=2,allow_nan=False)+'\n')
    result={'status':'completed','method':'Per-trait mixture of fixed TF-IDF and frozen general encoder heads',
        'encoder_weights':dict(zip(CRITERIA,weights)),'training_cv':by_criterion,
        'selection_scope':'Weights selected only from training-family OOF predictions, before development evaluation',
        'training_records_sha256':records_digest(training),'validation_records_sha256':records_digest(validation),
        'validation':summarize(validation,predictions),'new_paid_api_calls':0,'new_cloud_spend_usd':0,
        'test_evaluated':False,'elapsed_seconds':time.monotonic()-started,
        'limitation':'Training-CV selection is exploratory; current references are site labels, not examiner ratings',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'event':'stack_completed','weights':result['encoder_weights'],'validation_mae':result['validation']['selection_mae']}),flush=True)


if __name__=='__main__':main()
