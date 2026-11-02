"""Prepare a quality-gated local release and verify eight target-blind CPU/MPS pairs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from .data import CRITERIA
from .validation import records_digest
from .writing9_diverse import load_rows
from .qwen_numeric import MODEL,REVISION


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root,folder):
    quality=json.loads((root/'qwen-comparison/quality-comparison.json').read_text())
    if not quality.get('deployment_quality_eligible'):
        raise ValueError('The selected Qwen has not passed the registered deployment quality gate')
    freeze=json.loads((root/'qwen-comparison/candidate-freeze.json').read_text())
    if not freeze['actual_encoder_finetune_selected']:raise ValueError('Do not deploy a frozen head as fine-tuned Qwen')
    for name,expected in freeze['files_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Quality-checked model artifact changed')
    source=root/freeze['selected']['name']
    if folder.exists():
        from .numeric_serving import validate_release
        validate_release(folder)
        if sha(folder/'quality-comparison.json')!=sha(root/'qwen-comparison/quality-comparison.json'):
            raise ValueError('Existing stage belongs to a different comparison')
        return
    folder.mkdir(parents=True)
    (folder/'adapter').mkdir()
    for name in ['receipt.json','head.safetensors','adapter/adapter_config.json','adapter/adapter_model.safetensors']:
        shutil.copyfile(source/name,folder/name)
    shutil.copyfile(root/'qwen-comparison/quality-comparison.json',folder/'quality-comparison.json')
    names=['receipt.json','head.safetensors','adapter/adapter_config.json','adapter/adapter_model.safetensors','quality-comparison.json']
    manifest={'model':MODEL,'revision':REVISION,'candidate_freeze_sha256':sha(root/'qwen-comparison/candidate-freeze.json'),
              'files_sha256':{name:sha(folder/name) for name in names},
              'status':'staged_for_operational_checks','production_deployment_performed':False}
    (folder/'deployment-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from .numeric_serving import validate_release
    validate_release(folder)


def inputs(root):
    # Deterministic operational inputs from training, never chosen by model outputs.
    rows=load_rows(root/'data/train-pilot.jsonl')
    result=[]
    for kind in ['opinion','discussion','causes_solutions_or_two_questions','advantages_disadvantages']:
        pool=sorted([r for r in rows if r['question_kind']==kind],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
        result.extend(pool[:2])
    if len(result)!=8 or len({r['family'] for r in result})!=8:raise ValueError('Expected eight operational families')
    return result


def mps_check(root):
    import joblib
    import numpy as np
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from .qwen_evaluate import load_freeze
    from .qwen_numeric import load_base,build_numeric_scorer,batch_inputs
    from .local_baseline import rounded
    quality=json.loads((root/'qwen-comparison/quality-comparison.json').read_text())
    if not quality['deployment_quality_eligible']:raise ValueError('Quality gate failed')
    frozen,_=load_freeze(root)
    rows=inputs(root)
    tokenizer,base=load_base('mps')
    source=root/frozen['selected']['name']
    base=PeftModel.from_pretrained(base,source/'adapter',local_files_only=True).eval()
    scorer=build_numeric_scorer(base,joblib.load(root/frozen['selected']['warm_source']/'head.joblib')).to('mps')
    scorer.load_state_dict(load_file(str(source/'head.safetensors')),strict=False)
    scorer.eval();predictions=[]
    with torch.inference_mode():
        for row in rows:
            batch,mask=batch_inputs(tokenizer,[row],'mps')
            values=rounded(scorer(batch,mask).detach().cpu().numpy())[0]
            predictions.append(dict(zip(CRITERIA,values.tolist())))
    target=root/'qwen-comparison/operational-mps.json'
    if target.exists():raise ValueError('Operational reference already recorded')
    target.write_text(json.dumps({'input_sha256':records_digest(rows),'records':8,'question_and_essay_only':True,
        'candidate_freeze_sha256':sha(root/'qwen-comparison/candidate-freeze.json'),
        'predictions':predictions},indent=2)+'\n')


def cpu_check(root,folder):
    from huggingface_hub import snapshot_download
    from .numeric_serving import load,predict
    rows=inputs(root);reference=json.loads((root/'qwen-comparison/operational-mps.json').read_text())
    if reference['input_sha256']!=records_digest(rows):raise ValueError('Operational inputs changed')
    if reference['candidate_freeze_sha256']!=sha(root/'qwen-comparison/candidate-freeze.json'):
        raise ValueError('Operational reference belongs to another model')
    base=folder/'base'
    if not base.exists():
        cached=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
        base.symlink_to(cached,target_is_directory=True)
    if sha(base/'config.json')!='b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204':
        raise ValueError('CPU base cache differs from the pinned model')
    model,tokenizer,receipt=load(folder)
    actual=[predict(model,tokenizer,r['prompt'],r['essay']) for r in rows]
    matched=[a['scores']==b for a,b in zip(actual,reference['predictions'])]
    result={'records':8,'matched':sum(matched),'all_four_scores_exact':all(matched),
        'input_sha256':records_digest(rows),'candidate_freeze_sha256':reference['candidate_freeze_sha256'],
        'model':MODEL,'revision':REVISION,'cpu_latency_ms':[a['latency_ms'] for a in actual],
        'scope':'Eight operational parity pairs, not an accuracy benchmark or a guarantee for every input',
        'production_deployment_performed':False}
    (root/'qwen-comparison/cpu-operational-parity.json').write_text(json.dumps(result,indent=2)+'\n')
    if not all(matched):raise ValueError('CPU/MPS scoring parity failed; do not promote')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['prepare','mps','cpu'],required=True)
    p.add_argument('--root',default='runtime/ms3/writing9-diverse-20261102')
    p.add_argument('--folder',default='.ms3-numeric-serving-model')
    args=p.parse_args();root=Path(args.root);folder=Path(args.folder)
    if args.stage=='prepare':prepare(root,folder)
    elif args.stage=='mps':mps_check(root)
    else:cpu_check(root,folder)
    print(json.dumps({'event':'qwen_release_stage_completed','stage':args.stage,'production_deployment_performed':False}),flush=True)


if __name__=='__main__':main()
