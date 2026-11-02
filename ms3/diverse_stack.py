"""Registered text/encoder mixture selected exclusively from matching training OOF."""
import argparse
import hashlib
import json
from pathlib import Path

from .data import CRITERIA
from .local_baseline import rounded, text_input
from .validation import records_digest, summarize
from .writing9_diverse import load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--text', required=True)
    p.add_argument('--encoder', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    import numpy as np
    import joblib
    import wandb
    roots = {'text':Path(args.text),'encoder':Path(args.encoder)}
    receipts = {n:json.loads((r/'receipt.json').read_text()) for n,r in roots.items()}
    training = load_rows(Path(args.data)/'train.jsonl')
    validation = load_rows(Path(args.data)/'validation.jsonl')
    if not all(r['status']=='completed' and r['training_records_sha256']==records_digest(training)
               and r['validation_records_sha256']==records_digest(validation) for r in receipts.values()):
        raise ValueError('Mixture requires completed heads on identical data')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    y = np.array([[r['labels'][c] for c in CRITERIA] for r in training])
    oof = {}
    dev = {}
    for name,root in roots.items():
        archive = np.load(root/'training-oof.npz')
        selected = receipts[name]['selected_heads']
        oof[name] = np.column_stack([archive[selected[c]][:,i] for i,c in enumerate(CRITERIA)])
        models = joblib.load(root/'models.joblib')['heads']
        features = joblib.load(root/'vectorizer.joblib').transform([text_input(r) for r in validation]) if name=='text' else np.load(root/'features.npy')[len(training):]
        predictions = {n:models[n].predict(features) for n in set(selected.values())}
        dev[name] = np.column_stack([predictions[selected[c]][:,i] for i,c in enumerate(CRITERIA)])
    weights = []
    choices = {}
    for i,c in enumerate(CRITERIA):
        errors = {w:float(np.abs(rounded((1-w)*oof['text'][:,i]+w*oof['encoder'][:,i])-y[:,i]).mean())
                  for w in (0.,.25,.5,.75,1.)}
        selected = min(errors,key=lambda w:(errors[w],int(0<w<1),w))
        weights.append(selected)
        choices[c] = {'encoder_weight':selected,'train_oof_mae_by_weight':errors}
    w = np.array(weights)
    raw = (1-w)*dev['text']+w*dev['encoder']
    predictions = [dict(zip(CRITERIA,v.tolist())) for v in rounded(raw)]
    metrics = summarize(validation,predictions)
    (output/'validation-predictions.json').write_text(json.dumps([
        {'id':r['id'],'reference':r['labels'],'prediction':v,'raw_prediction':dict(zip(CRITERIA,a.tolist()))}
        for r,v,a in zip(validation,predictions,raw)],indent=2)+'\n')
    files = [p for r in roots.values() for p in [r/'receipt.json',r/'models.joblib',r/'training-oof.npz']]
    receipt = {'status':'completed','method':'Registered criterion-wise text4096/encoder4096 mixture',
        'encoder_weights':dict(zip(CRITERIA,weights)),'training_choices':choices,
        'training_records_sha256':records_digest(training),'validation_records_sha256':records_digest(validation),
        'component_files_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'selection_scope':'Mixture weights from training-family OOF only, development used only to choose between registered candidates',
        'validation':metrics,'test_evaluated':False,'new_paid_api_calls':0,'new_cloud_spend_usd':0,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with wandb.init(project='stepwise-ms3',entity='bel472-kkr',mode='offline',dir=str(output),
        name='diverse-mixture-4096',group='ms3-writing9-diverse-20261102',config={'encoder_weights':receipt['encoder_weights'],
            'training':len(training),'test_evaluated':False,'scope':'Writing9 site labels, not examiner ratings'},
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com',disable_git=True)) as run:
        run.log({'validation/mae':metrics['selection_mae'],**{f'validation/{c}/mae':metrics['by_criterion'][c]['mae'] for c in CRITERIA}})
        receipt['wandb_offline_id'] = run.id
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'event':'diverse_mixture_completed','weights':receipt['encoder_weights'],
                      'development_mae':metrics['selection_mae']}),flush=True)


if __name__=='__main__':
    main()
