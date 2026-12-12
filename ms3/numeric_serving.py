"""Verified numeric adapter/head loading in the isolated model worker."""
import hashlib
import json
from pathlib import Path
import time


def validate_release(folder):
    folder=Path(folder)
    manifest=json.loads((folder/'deployment-manifest.json').read_text())
    if manifest.get('protocol') == 'matched-writing9-72-v1':
        from .matched_release import validate
        verified = validate(folder)
        if verified['scorer_format'] != 'qwen-numeric-v1':
            raise ValueError('Expected a verified Qwen release')
        return verified
    required={'receipt.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','head.safetensors','quality-comparison.json'}
    if set(manifest['files_sha256'])!=required:raise ValueError('Incomplete quality-checked release manifest')
    for name,expected in manifest['files_sha256'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Qwen scoring artifact differs from quality-checked checkpoint')
    quality=json.loads((folder/'quality-comparison.json').read_text())
    if (not quality.get('registered_clear_win_target_met') or not quality.get('additional_model_comparison_disclosed')
        or quality.get('candidate_model')!='Qwen/Qwen3.5-0.8B' or quality.get('records')!=32
        or not quality.get('actual_encoder_finetune_selected')):
        raise ValueError('Qwen has not passed the registered deployment quality gate')
    return manifest


def load(folder):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    from .qwen_numeric import MODEL,REVISION,pooled_features
    folder=Path(folder)
    receipt=json.loads((folder/'receipt.json').read_text())
    if receipt.get('status')!='completed' or receipt.get('model')!=MODEL or receipt.get('revision')!=REVISION or not receipt.get('actual_encoder_finetune_selected'):
        raise ValueError('A successful selected fine-tuned Qwen numeric receipt is required')
    if receipt.get('reload_maximum_difference',1)>2e-4 or not receipt.get('frozen_probes_unchanged'):
        raise ValueError('Qwen parameter/reload verification failed')
    validate_release(folder)
    tokenizer=AutoTokenizer.from_pretrained(folder/'base',local_files_only=True)
    tokenizer.padding_side='right'
    base=Qwen3_5ForCausalLM.from_pretrained(folder/'base',dtype=torch.float32,
        attn_implementation='eager',local_files_only=True)
    base=PeftModel.from_pretrained(base,folder/'adapter',local_files_only=True).eval()
    state=load_file(str(folder/'head.safetensors'))
    expected={'feature_mean','feature_scale','head.weight','head.bias'}
    if set(state)!=expected or not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid numeric head state')
    if not state['feature_scale'].gt(0).all():raise ValueError('Invalid feature scaling')
    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__();self.base=base
            self.register_buffer('feature_mean',state['feature_mean'])
            self.register_buffer('feature_scale',state['feature_scale'])
            self.head=torch.nn.Linear(len(self.feature_mean),4)
            with torch.no_grad():
                self.head.weight.copy_(state['head.weight']);self.head.bias.copy_(state['head.bias'])
        def forward(self,batch,mask):
            return self.head((pooled_features(self.base,batch,mask)-self.feature_mean)/self.feature_scale)
    return Scorer().eval(),tokenizer,receipt


def predict(model,tokenizer,prompt,essay):
    import torch
    from .qwen_numeric import batch_inputs
    from .data import CRITERIA
    started=time.monotonic()
    batch,mask=batch_inputs(tokenizer,[{'prompt':prompt,'essay':essay}],'cpu')
    with torch.inference_mode():raw=model(batch,mask)[0]
    if not torch.isfinite(raw).all():raise ValueError('Nonfinite numeric Qwen score')
    values=(raw.clamp(0,9)*2).round()/2
    return {'scores':dict(zip(CRITERIA,values.tolist())),
        'latency_ms':round((time.monotonic()-started)*1000)}
