"""Development-only training for the separately registered zero-cost 2B pilot."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from . import qwen_capacity_development as protocol
from . import qwen_numeric as numeric
from .data import CRITERIA
from .validation import records_digest, wandb_metrics


def register(root):
    identity = protocol.register(root)
    proof = json.loads((root/'probe.json').read_text())
    if (proof['model'] != protocol.MODEL or proof['revision'] != protocol.REVISION
            or not proof['resource_screen_passed'] or proof['elapsed_seconds'] > 90
            or proof['records'] != 8 or not proof['only_training_rows']):
        raise ValueError('A complete successful pinned2B training-only resource probe is required')
    expected = {
        'training_source_sha256': protocol.sha(__file__),
        'parent_plan_sha256': protocol.sha(root/'development-plan.json'),
        'numeric_source_sha256': protocol.sha(numeric.__file__),
        'probe_sha256': protocol.sha(root/'probe.json'),
        'head_init_source_sha256': protocol.sha(Path(__file__).with_name('qwen_head_init.py')),
        'eligibility_source_sha256': protocol.sha(Path(__file__).with_name('qwen_evaluate.py')),
        'validation_source_sha256': protocol.sha(Path(__file__).with_name('validation.py')),
        'reference_development_sha256': protocol.sha(protocol.SCALE/'comparison/development-diagnostics.json'),
        'training_records_sha256': identity['training_records_sha256'],
        'development_records_sha256': identity['development_records_sha256'],
        'paid_cap_usd': 0, 'test_evaluated': False,
    }
    path = root/'training-plan.json'
    if path.exists():
        old = json.loads(path.read_text())
        if any(old.get(k) != v for k, v in expected.items()):
            raise ValueError('Registered training inputs or source changed')
    else:
        path.write_text(json.dumps({'registered_at_utc': datetime.now(timezone.utc).isoformat(), **expected}, indent=2)+'\n')
    return expected


def adaptation_screen(root):
    from .qwen_evaluate import eligible
    metrics = json.loads((root/'frozen-1024/receipt.json').read_text())['validation']
    previous = json.loads((protocol.SCALE/'comparison/development-diagnostics.json').read_text())['finetune-4096']['validation']
    gain = previous['selection_mae']-metrics['selection_mae']
    regression = {c: metrics['by_criterion'][c]['mae']-previous['by_criterion'][c]['mae'] for c in CRITERIA}
    passed = metrics['valid'] == 256 and eligible(metrics) and gain >= .03 and max(regression.values()) <= .1
    result = {'passed': passed, 'development_gain_vs_scale': gain, 'criterion_regressions': regression}
    (root/'adapter-development-screen.json').write_text(json.dumps(result, indent=2)+'\n')
    if not passed:
        raise ValueError('Development gate failed: no adapter, held-out or paid run')


def initialize_head(root):
    import joblib
    import numpy as np
    from .local_baseline import rounded
    from .qwen_head_init import combine
    original = root/'frozen-1024'
    target = root/'selected-head-1024'
    target.mkdir(exist_ok=False)
    receipt = json.loads((original/'receipt.json').read_text())
    models = joblib.load(original/'models.joblib')
    head = combine(models['heads'], models['selected'])
    values = np.load(original/'features.npy')[1024:]
    expected = np.column_stack([models['heads'][alpha].predict(values)[:, i] for i, alpha in enumerate(models['selected'])])
    actual = head.predict(values)
    difference = float(np.abs(expected-actual).max())
    if difference > 1e-5 or not np.array_equal(rounded(actual), rounded(expected)):
        raise ValueError('Combined head differs from training-CV selected heads')
    joblib.dump(head, target/'head.joblib')
    (target/'features.npy').symlink_to('../frozen-1024/features.npy')
    receipt.update(parent_receipt_sha256=protocol.sha(original/'receipt.json'), head_combination_maximum_difference=difference)
    (target/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['features', 'finetune'], required=True)
    parser.add_argument('--root', default='runtime/ms3/writing9-capacity-development-20261103')
    args = parser.parse_args()
    root = Path(args.root)
    registered = register(root)
    if args.stage == 'finetune':
        adaptation_screen(root)
        initialize_head(root)
    output = root/('frozen-1024' if args.stage == 'features' else 'finetune-1024')
    output.mkdir(exist_ok=False)
    import wandb
    run = wandb.init(project='stepwise-ms3', entity='bel472-kkr', mode='offline', dir=str(output),
                     name='qwen35-2b-development-'+args.stage, group='ms3-writing9-capacity-development-20261103',
                     config=registered, settings=wandb.Settings(disable_git=True, base_url='https://api.forge.coreweave.com'))
    numeric.MODEL, numeric.REVISION = protocol.MODEL, protocol.REVISION
    original = numeric.summarize
    def monitored(rows, predictions):
        if len(rows) != 256 or records_digest(rows) != registered['development_records_sha256']:
            raise ValueError('Monitor may evaluate only the registered development split')
        metrics = original(rows, predictions)
        wandb.log(wandb_metrics(metrics, prefix='development_full'), commit=False)
        with (output/'development-checkpoints.jsonl').open('a') as stream:
            stream.write(json.dumps(metrics, allow_nan=False)+'\n')
        return metrics
    numeric.summarize = monitored
    options = argparse.Namespace(data=str(protocol.DATA), train_split='train-pilot', device='mps',
        allow_download=False, batch_size=1, frozen=str(root/'selected-head-1024'),
        max_steps=32, timeout_seconds=1800, adapter_lr=.0002, head_lr=.00001)
    started = time.monotonic()
    try:
        result = numeric.feature_stage(options, output) if args.stage == 'features' else numeric.finetune_stage(options, output)
        if (result['model'] != protocol.MODEL or result['revision'] != protocol.REVISION
                or result['training_records_sha256'] != registered['training_records_sha256']
                or result['validation_records_sha256'] != registered['development_records_sha256']):
            raise ValueError('Training model or split differs from registration')
        result.update(training_plan_sha256=protocol.sha(root/'training-plan.json'),
                      wandb_offline_id=run.id, actual_local_elapsed_seconds=time.monotonic()-started)
        (output/'receipt.json').write_text(json.dumps(result, indent=2)+'\n')
        run.summary.update({'status': 'completed', 'development_mae': result['validation']['selection_mae'] if args.stage == 'features' else result['best']['mae']})
    except BaseException as error:
        (output/'failure.json').write_text(json.dumps({'error_type': type(error).__name__})+'\n')
        run.finish(exit_code=1)
        raise
    finally:
        numeric.summarize = original
    run.finish()
    print(json.dumps({'event': 'capacity_development_'+args.stage+'_completed'}), flush=True)


if __name__ == '__main__':
    main()
