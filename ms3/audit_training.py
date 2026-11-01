"""CPU-only audit of frozen MS3 data, actual encoding/collation and LoRA coverage.

No model weights, W&B key, cloud job or production change is needed. The original
nested encoder/collator/Trainer class are extracted from this repository's train.py
so this audit exercises that code, rather than a rewritten approximation.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

from .data import CRITERIA, FIELDS
from .metrics import evaluate
from .train import messages, read_rows

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts(rows):
    return {c: dict(sorted(Counter(str(r['labels'][c]) for r in rows).items())) for c in CRITERIA}


def data_audit(args):
    import pyarrow.parquet as pq
    lock = json.loads((ROOT/'data/ms3/sources.lock.json').read_text())['sources'][0]
    assert sha(args.source) == lock['sha256'], 'Raw source digest differs'
    raw = pq.read_table(args.source).to_pylist()
    by_id = {r['essay_id']: r for r in raw}
    assert len(by_id) == len(raw)
    full = {s: read_rows(Path(args.full_data)/(s+'.jsonl'), 100000) for s in ('train','validation','test')}
    selected = read_rows(Path(args.data)/'train.jsonl', 100000)
    label_errors = text_errors = 0
    for r in [x for split in full.values() for x in split] + selected:
        original = by_id[r['id']]
        label_errors += r['labels'] != dict(zip(CRITERIA, [float(original[k]) for k in FIELDS]))
        text_errors += r['prompt'] != original['question'].strip() or r['essay'] != original['essay_text'].strip()
    assert label_errors == text_errors == 0
    assert {r['id'] for r in selected} <= {r['id'] for r in full['train']}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not ({r['family'] for r in full[a]} & {r['family'] for r in full[b]})
    config = json.loads((ROOT/'ms3/config-subset.json').read_text())
    assert sha(Path(args.data)/'train.jsonl') == config['expected_training_sha256']
    validation = read_rows(Path(args.data)/'validation.jsonl', config['validation_limit'])
    mode = {c: Counter(r['labels'][c] for r in selected).most_common(1)[0][0] for c in CRITERIA}
    median = {c: statistics.median(r['labels'][c] for r in selected) for c in CRITERIA}
    predictions = json.loads(Path(args.predictions).read_text())
    contexts = []
    for pair,n in sorted(Counter((p['prediction']['TR'],p['prediction']['CC']) for p in predictions).items()):
        support = [r for r in selected if (r['labels']['TR'],r['labels']['CC']) == pair]
        lr = Counter(r['labels']['LR'] for r in support)
        gra = Counter(r['labels']['GRA'] for r in support if r['labels']['LR']==4)
        contexts.append({'TR_CC':pair,'test_predictions':n,'training_support':len(support),
                         'LR_conditional_mode':lr.most_common(1)[0],
                         'GRA_conditional_mode_given_LR4':gra.most_common(1)[0]})
    return {'raw_source_sha256':lock['sha256'],'raw_records':len(raw),
        'unique_source_ids':len(by_id),'full_clean_records':sum(map(len,full.values())),
        'mapped_label_mismatches':label_errors,'mapped_text_mismatches':text_errors,
        'family_overlap_count':0,'selected_training_records':len(selected),
        'training_pool_counts':counts(full['train']),'selected_training_counts':counts(selected),
        'validation_selected_counts':counts(validation),
        'training_mode':mode,'training_median':median,
        'LR4_rows':sum(r['labels']['LR']==4 for r in selected),
        'LR4_and_GRA4_rows':sum(r['labels']['LR']==4 and r['labels']['GRA']==4 for r in selected),
        'generated_prefix_label_modes':contexts,
        'validation_label_only_mode_mae':evaluate([r['labels'] for r in validation],[mode]*len(validation))['macro_mae_valid'],
        'validation_label_only_median_mae':evaluate([r['labels'] for r in validation],[median]*len(validation))['macro_mae_valid']}


def actual_training_definitions(namespace):
    source = ast.parse((ROOT/'ms3/train.py').read_text())
    main = next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    definitions = [n for n in main.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))
                   and n.name in {'encoded','collate','CompletionTrainer'}]
    assert len(definitions)==3
    exec(compile(ast.fix_missing_locations(ast.Module(body=definitions,type_ignores=[])),
                 str(ROOT/'ms3/train.py'),'exec'),namespace)
    return source


def model_audit(args):
    import torch
    import transformers
    import peft
    from transformers import AutoConfig,AutoTokenizer,Qwen3_5ForCausalLM,Trainer
    from peft import LoraConfig,get_peft_model
    from .completion_loss import completion_loss
    torch.set_num_threads(2)
    config=json.loads((ROOT/'ms3/config-subset.json').read_text())
    config.update(batch_size=4,gradient_accumulation_steps=2)
    tokenizer=AutoTokenizer.from_pretrained(config['model'],revision=config['revision'],local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    class CaptureDataset:
        @staticmethod
        def from_list(rows):return rows
    ns={'__name__':'ms3_training_audit','Trainer':Trainer,'completion_loss':completion_loss,
        'config':config,'tokenizer':tokenizer,'args':SimpleNamespace(data=args.data),
        'run':SimpleNamespace(summary={}), 'samples_used':{},'Dataset':CaptureDataset,
        'Path':Path,'read_rows':read_rows,'messages':messages,'json':json,'torch':torch}
    source=actual_training_definitions(ns)
    target_variants={};target_lengths=Counter();prompt_equal=0;verified=0
    for split,limit in [('train',2048),('validation',128)]:
        encoded=ns['encoded'](split,limit)
        rows=read_rows(Path(args.data)/(split+'.jsonl'),limit)
        assert len(encoded)==len(rows), 'Some selected records were excluded by the encoder'
        for row,feature in zip(rows,encoded):
            expected=tokenizer(json.dumps(row['labels'],separators=(',',':'))+tokenizer.eos_token,
                               add_special_tokens=False)['input_ids']
            observed=[x for x in feature['labels'] if x!=-100]
            assert observed==expected, 'Answer supervision missing or reordered'
            boundary=len(feature['input_ids'])-len(expected)
            inference=tokenizer.apply_chat_template(messages(row),add_generation_prompt=True,
                            enable_thinking=False,return_dict=True)['input_ids']
            assert feature['input_ids'][:boundary]==inference
            assert feature['labels'][:boundary]==[-100]*boundary
            prompt_equal+=1;verified+=1;target_lengths[len(observed)]+=1
            for i,token in enumerate(observed):target_variants.setdefault(i,set()).add(token)
        for a,b in zip(encoded[::2],encoded[1::2]):
            batch=ns['collate']([a,b])
            for i,feature in enumerate([a,b]):
                n=len(feature['input_ids'])
                assert batch['labels'][i,:n].tolist()==feature['labels']
                assert (batch['labels'][i,n:]==-100).all() and (batch['attention_mask'][i,n:]==0).all()
    config_object=AutoConfig.from_pretrained(config['model'],revision=config['revision'],local_files_only=True).text_config
    target_call=next(n for n in ast.walk(source) if isinstance(n,ast.Call)
                     and isinstance(n.func,ast.Name) and n.func.id=='LoraConfig')
    targets=ast.literal_eval(next(k.value for k in target_call.keywords if k.arg=='target_modules'))
    coverage={}
    for label,modules in [('current',targets),('untrained_all_linear_candidate','all-linear')]:
        with torch.device('meta'):
            model=Qwen3_5ForCausalLM(config_object)
            model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=modules,task_type='CAUSAL_LM'))
        names=[n for n,m in model.named_modules() if hasattr(m,'lora_A')]
        blocks=sorted({int(n.split('.layers.')[1].split('.')[0]) for n in names if '.layers.' in n})
        coverage[label]={'targets':modules,'adapted_decoder_blocks':blocks,
                         'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                         'projection_types':dict(Counter(n.rsplit('.',1)[-1] for n in names))}
        del model
    from .loss_check import check
    numerical=check()
    return {'versions':{'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__},
        'pre_arrow_encoder_records_verified':verified,'train_predict_prefix_equal_records':prompt_equal,
        'score_target_mask_and_padding':'passed','target_token_length_counts':dict(target_lengths),
        'variable_target_token_positions_zero_based':[i for i,v in target_variants.items() if len(v)>1],
        'decoder_layers':config_object.num_hidden_layers,'layer_types':dict(Counter(config_object.layer_types)),
        'adapter_coverage':coverage,'loss_and_gradients':numerical,
        'scope':'Real encoder/collator before Dataset.from_list; meta architecture without base weights; tiny CPU numerical checks. No new full-model training or causal ablation.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True);p.add_argument('--data',required=True)
    p.add_argument('--full-data',required=True);p.add_argument('--predictions',required=True)
    p.add_argument('--data-python',default=sys.executable)
    p.add_argument('--phase',choices=['all','data'],default='all');p.add_argument('--output')
    args=p.parse_args()
    if args.phase=='data':print(json.dumps(data_audit(args)));return
    if not args.output:
        p.error('--output is required for the all phase')
    command=[args.data_python,'-m','ms3.audit_training','--phase','data','--source',args.source,
             '--data',args.data,'--full-data',args.full_data,'--predictions',args.predictions]
    raw=subprocess.run(command,capture_output=True,text=True,check=True,cwd=ROOT)
    report={'source_files_sha256':{n:sha(ROOT/n) for n in ['ms3/data.py','ms3/subset.py','ms3/train.py','ms3/completion_loss.py']},
            'data':json.loads(raw.stdout),'training':model_audit(args),
            'conclusion_boundary':'Confirmed configuration/monitoring limitations and label-prior shortcut evidence; no controlled retraining to identify a unique cause.'}
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':'audit_passed','output':args.output,'mapping_mismatches':report['data']['mapped_label_mismatches'],
                      'current_adapted_blocks':len(report['training']['adapter_coverage']['current']['adapted_decoder_blocks'])}))


if __name__=='__main__':main()
