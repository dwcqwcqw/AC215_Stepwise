"""Optional trained scorer; isolated from the established Gemini feedback flow."""
from functools import lru_cache
from shared import calibration
import json
import math
import os
from pathlib import Path
import threading
import selectors
import subprocess

LOCK = threading.Lock()
CRITERIA = ('TR', 'CC', 'LR', 'GRA')
NOTICE = 'Research model trained on third-party labels; not calibrated to official examiner scores.'


class ResearchModelUnavailable(RuntimeError):
    pass


class ResearchInputTooLong(ValueError):
    pass


class ResearchWorker:
    """Persistent private pipe to an isolated model environment; no network listener."""
    def __init__(self, command=None):
        self.process = subprocess.Popen(command or [os.environ['MS3_WORKER_PYTHON'], '-u',
                                        '-m', 'ms3.serve_worker'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()

    def request(self, prompt, essay, timeout=280):
        try:
            self.process.stdin.write(json.dumps({'prompt': prompt, 'essay': essay}) + '\n')
            self.process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout, selectors.EVENT_READ)
                if not selector.select(timeout):
                    raise TimeoutError('Research model response deadline exceeded')
            response = json.loads(self.process.stdout.readline(1_000_000))
            if response.get('error') == 'input_too_long':
                raise ResearchInputTooLong('This essay exceeds the research scorer context limit.')
            if response.get('ok') is not True:
                raise ResearchModelUnavailable('The research model could not complete this request.')
            result = response['result']
            validate_scores(result['scores'])
            return result
        except ResearchInputTooLong:
            raise
        except Exception as error:
            self.close()
            worker.cache_clear()
            raise ResearchModelUnavailable('The research model is temporarily unavailable.') from error


@lru_cache(maxsize=1)
def worker():
    return ResearchWorker()


def validate_scores(scores):
    if not isinstance(scores, dict) or set(scores) != set(CRITERIA):
        raise ResearchModelUnavailable('The research model did not return four valid criterion scores.')
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or
           not math.isfinite(v) or not 0 <= v <= 9 for v in scores.values()):
        raise ResearchModelUnavailable('The research model returned an invalid band value.')
    return scores


@lru_cache(maxsize=1)
def load_model():
    folder = Path(os.environ.get('MS3_MODEL_DIR', '/opt/stepwise-ms3-model'))
    if not (folder / 'adapter' / 'adapter_config.json').is_file() or not (folder / 'receipt.json').is_file():
        raise ResearchModelUnavailable('The trained research scorer is not installed on this deployment.')
    receipt = json.loads((folder / 'receipt.json').read_text())
    if receipt.get('status') != 'completed':
        raise ResearchModelUnavailable('A completed training receipt is required.')
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(folder / 'base', local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    base = Qwen3_5ForCausalLM.from_pretrained(folder / 'base', torch_dtype=torch.float32,
                                            local_files_only=True)
    model = PeftModel.from_pretrained(base, folder / 'adapter', local_files_only=True).eval()
    return model, tokenizer, receipt


def numeric_artifact_status():
    folder = Path(os.environ.get('MS3_MODEL_DIR', '/opt/stepwise-ms3-model'))
    scorer_format = os.environ.get('MS3_SCORER_FORMAT')
    if scorer_format == 'modernbert-moe-v1':
        from ms3.matched_release import validate
        if validate(folder)['scorer_format'] != scorer_format:
            raise ResearchModelUnavailable('The verified ModernBERT MoE release is unavailable.')
    elif scorer_format == 'qwen-numeric-v1':
        from ms3.numeric_serving import validate_release
        validate_release(folder)
    else:
        raise ResearchModelUnavailable('A verified numeric scoring model is required.')
    receipt = json.loads((folder / 'receipt.json').read_text())
    if not receipt.get('actual_encoder_finetune_selected'):
        raise ResearchModelUnavailable('The verified fine-tuned numeric scoring model is unavailable.')
    layer = calibration.load()
    if layer and layer['checkpoint'] != receipt.get('checkpoint_sha256'):
        raise ResearchModelUnavailable('Calibration does not match the serving checkpoint.')
    return {'calibration': layer['data_sha256'][:12] if layer else None,
        'model':receipt['model'],'revision':receipt['revision'],'scorer_format':scorer_format,
        'target_blind':True,'actual_encoder_finetune_selected':True,'quality_gate':'passed'}


@lru_cache(maxsize=1)
def load_numeric_model():
    from ms3.numeric_serving import load
    return load(Path(os.environ.get('MS3_MODEL_DIR','/opt/stepwise-ms3-model')))


def numeric_score(prompt,essay):
    from ms3.numeric_serving import predict
    from ms3.qwen_numeric import MODEL,REVISION
    model,tokenizer,receipt=load_numeric_model()
    try:result=predict(model,tokenizer,prompt,essay)
    except ValueError as error:
        if 'exceeds registered context' in str(error):
            raise ResearchInputTooLong('This essay exceeds the scoring context limit; please shorten it.') from error
        raise ResearchModelUnavailable('The numeric scoring service could not complete this request.') from error
    return {'mode':'qwen_numeric_finetuned','scores':validate_scores(result['scores']),
        'model':MODEL,'model_revision':REVISION,'target_blind':True,
        'actual_encoder_finetune_selected':True,'training_run_id':receipt.get('wandb_offline_id'),
        'data_sha256':receipt['training_records_sha256'],'latency_ms':result['latency_ms'],'notice':NOTICE}



@lru_cache(maxsize=1)
def load_moe_model():
    from ms3.modernbert_moe import load_base
    numeric_artifact_status()
    folder = Path(os.environ.get('MS3_MODEL_DIR', '/opt/stepwise-ms3-model'))
    encoder, head, tokenizer = load_base('cpu', folder / 'model.safetensors',
                                         tokenizer_dir=folder / 'modernbert-tokenizer')
    receipt = json.loads((folder / 'receipt.json').read_text())
    return encoder, head, tokenizer, receipt


def moe_score(prompt, essay):
    import time
    import torch
    from ms3.local_baseline import rounded
    from ms3.modernbert_moe import MODEL, REVISION, encode, batch, pool
    start = time.monotonic()
    encoder, head, tokenizer, receipt = load_moe_model()
    try:
        tokens = encode(tokenizer, [{'prompt': prompt, 'essay': essay}])
    except ValueError as error:
        raise ResearchInputTooLong('This essay exceeds the scoring context limit; please shorten it.') from error
    with torch.inference_mode():
        result = rounded(head(pool(encoder, *batch(tokenizer, tokens, [0], 'cpu'))).numpy())[0]
    layer = calibration.load()
    scores = calibration.apply(result.tolist(), layer['coefficients']) if layer else result.tolist()
    return {'mode': 'modernbert_moe_finetuned', 'scores': validate_scores(dict(zip(CRITERIA, scores))),
            'calibration': layer['data_sha256'][:12] if layer else None,
            'model': MODEL, 'model_revision': REVISION, 'target_blind': True,
            'actual_encoder_finetune_selected': True,
            'training_run_id': receipt['wandb_run_id'], 'data_sha256': receipt['training_records_sha256'],
            'checkpoint_sha256': receipt['checkpoint_sha256'],
            'latency_ms': round((time.monotonic() - start) * 1000), 'notice': NOTICE}


def score(prompt, essay):
    from ms3.train import predict
    with LOCK:
        if os.environ.get('MS3_WORKER_PYTHON'):
            return worker().request(prompt, essay)
        if os.environ.get('MS3_SCORER_FORMAT')=='qwen-numeric-v1':
            return numeric_score(prompt,essay)
        if os.environ.get('MS3_SCORER_FORMAT') == 'modernbert-moe-v1':
            return moe_score(prompt, essay)
        model, tokenizer, receipt = load_model()
        result = predict(model, tokenizer, {'prompt': prompt, 'essay': essay},
                         receipt['config']['max_length'])
    if result.get('error'):
        raise ResearchInputTooLong('This essay exceeds the research scorer context limit.')
    return {'mode': 'trained_research_scorer', 'scores': validate_scores(result['prediction']),
            'model': receipt['config']['model'], 'model_revision': receipt['config']['revision'],
            'training_run_id': receipt.get('wandb_run_id'),
            'data_sha256': receipt['data_audit']['source_sha256'],
            'latency_ms': result['latency_ms'], 'notice': NOTICE}
