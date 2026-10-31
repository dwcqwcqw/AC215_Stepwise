"""Optional trained scorer; isolated from the established Gemini feedback flow."""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import threading

LOCK = threading.Lock()
CRITERIA = ('TR', 'CC', 'LR', 'GRA')
NOTICE = 'Research model trained on third-party labels; not calibrated to official examiner scores.'


class ResearchModelUnavailable(RuntimeError):
    pass


class ResearchInputTooLong(ValueError):
    pass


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


def score(prompt, essay):
    from ms3.train import predict
    with LOCK:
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
