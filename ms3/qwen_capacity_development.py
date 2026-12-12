"""A new, zero-cloud-cost development pilot after the failed frozen16 comparison.

This does not reopen the earlier conditional capacity protocol. It cannot read
held-out predictions, call a paid provider, or authorize deployment.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

from . import qwen_numeric as numeric
from .validation import records_digest

MODEL = 'Qwen/Qwen3.5-2B'
REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
WEIGHT_BYTES = 4548221488
DATA = Path('runtime/ms3/writing9-diverse-20261102/data')
SCALE = Path('runtime/ms3/writing9-scale-20261103')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def register(root):
    comparison = SCALE/'comparison/quality-comparison.json'
    result = json.loads(comparison.read_text())
    if (result['evaluation_protocol'] != 'writing9-scale-20261103-fresh16'
            or result['records'] != 16 or result['registered_clear_win_target_met']):
        raise ValueError('Require the completed, unsuccessful frozen16 comparison')
    training = numeric.check_rows(DATA, 'train-pilot')
    development = numeric.check_rows(DATA, 'validation')
    if len(training) != 1024 or len(development) != 256:
        raise ValueError('Keep the existing training/development split')
    if {r['family'] for r in training} & {r['family'] for r in development}:
        raise ValueError('Training/development overlap')
    identity = {
        'model': MODEL, 'revision': REVISION, 'wrapper_sha256': sha(__file__),
        'numeric_source_sha256': sha(numeric.__file__),
        'prior_negative_comparison_sha256': sha(comparison),
        'training_records_sha256': records_digest(training),
        'development_records_sha256': records_digest(development),
        'training_records': 1024, 'development_records': 256,
        'new_cloud_gpu_or_api_cap_usd': 0,
        'test_prediction_authorized': False, 'deployment_authorized': False,
        'recipe': 'FP32/eager MPS; full text; batch1; essay mean/last token; train-family3fold ridge CV100/1000/10000',
        'resource_gate': '8 shortest/longest training cases; finite4096 features; <=90seconds; >=8GiB disk headroom',
        'development_gate': 'Before any adapter: MAE at least0.03 below selected0.8B1.2470703125, all256 valid, no trait regression>0.10, no95percent dominant score',
        'adapter_limit': 'At most one32step rank8 last-attention q/v trial, effective batch8, adapter2e-4/head1e-5,1800seconds; development-only selection',
        'independence': 'Prior16 and32 tests are exposed and cannot confirm a future candidate; unused16 remain unpredicted. No test-guided feature or criterion changes.',
        'future_paid_control': 'Requires a separate prospective freeze and fresh funding review within cumulativeUSD50 and dailyUSD10 reserve; this script has no paid/test stage.',
    }
    root.mkdir(parents=True, exist_ok=True)
    path = root/'development-plan.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(k) != v for k, v in identity.items()):
            raise ValueError('Registered development protocol changed')
    else:
        path.write_text(json.dumps({'registered_at_utc': datetime.now(timezone.utc).isoformat(), **identity}, indent=2)+'\n')
    return identity


def download(root):
    from huggingface_hub import snapshot_download
    if (root/'download-receipt.json').exists():
        raise ValueError('Do not repeat the completed model download')
    if shutil.disk_usage(root).free < WEIGHT_BYTES + 8*1024**3:
        raise ValueError('Insufficient disk headroom for this local pilot')
    folder = Path(snapshot_download(MODEL, revision=REVISION, token=False,
                  max_workers=2, allow_patterns=['*.json', '*.txt', '*.safetensors', '*.jinja']))
    weights = list(folder.glob('*.safetensors'))
    if sum(p.stat().st_size for p in weights) != WEIGHT_BYTES:
        raise ValueError('Unexpected pinned model weight size')
    (root/'download-receipt.json').write_text(json.dumps({
        'status': 'completed', 'model': MODEL, 'revision': REVISION,
        'weight_sha256': {p.name: sha(p) for p in weights}, 'paid_spend_usd': 0,
    }, indent=2)+'\n')


def probe(root):
    import numpy as np
    if (root/'probe.json').exists():
        raise ValueError('Do not repeat a completed resource probe')
    rows = sorted(numeric.check_rows(DATA, 'train-pilot'), key=lambda r: (len(r['essay']), r['id']))
    tokenizer, model = numeric.load_base('mps')
    started = time.monotonic()
    values = numeric.extract(model, tokenizer, rows[:4]+rows[-4:], 'mps', 1)
    elapsed = time.monotonic()-started
    passed = values.shape == (8, 4096) and bool(np.isfinite(values).all()) and elapsed <= 90
    result = {'status': 'completed', 'resource_screen_passed': passed,
              'model': MODEL, 'revision': REVISION, 'records': 8,
              'elapsed_seconds': elapsed, 'only_training_rows': True,
              'full_text_no_truncation': True, 'paid_spend_usd': 0}
    (root/'probe.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'event': 'development_capacity_probe', **result}), flush=True)
    if not passed:
        raise ValueError('Resource screen failed; no supervised run or paid fallback')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['register', 'download', 'probe'], required=True)
    parser.add_argument('--root', default='runtime/ms3/writing9-capacity-development-20261103')
    args = parser.parse_args()
    root = Path(args.root)
    register(root)
    # Process-local model choice; previously frozen source stays byte-identical.
    numeric.MODEL, numeric.REVISION = MODEL, REVISION
    if args.stage == 'download':
        download(root)
    elif args.stage == 'probe':
        if not (root/'download-receipt.json').exists():
            raise ValueError('Verify the pinned model download first')
        probe(root)


if __name__ == '__main__':
    main()
