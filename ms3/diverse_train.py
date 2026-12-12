"""Local, training-family CV scoring-head experiments on the new frozen sample."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from .data import CRITERIA
from .local_baseline import make_features, rounded, text_input
from .validation import records_digest, summarize
from .writing9_diverse import load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='runtime/ms3/writing9-diverse-20261102/data')
    p.add_argument('--train-split', choices=['train-pilot', 'train'], default='train-pilot')
    p.add_argument('--mode', choices=['text', 'encoder'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--feature-cache', help='Prior extraction to reuse by verified record ID/content')
    p.add_argument('--device', choices=['mps','cuda'], default='mps')
    p.add_argument('--allow-download', action='store_true', help='Fetch the pinned general encoder in cloud runtime')
    args = p.parse_args()
    import joblib
    import numpy as np
    import wandb
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    started = time.monotonic()
    data = Path(args.data)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    audit = json.loads((data/'audit.json').read_text())
    training = load_rows(data/(args.train_split+'.jsonl'))
    validation = load_rows(data/'validation.jsonl')
    for name, rows in [(args.train_split, training), ('validation', validation)]:
        if records_digest(rows) != audit['splits'][name]['records_sha256']:
            raise ValueError('Registered dataset changed')
    if {r['family'] for r in training} & {r['family'] for r in validation}:
        raise ValueError('Training/development family leakage')
    config = {'mode': args.mode, 'training_essays': len(training), 'development_essays': len(validation),
        'training_records_sha256': records_digest(training), 'validation_records_sha256': records_digest(validation),
        'model_selection': 'Training-family three-fold OOF only; test unopened',
        'label_scope': audit['label_scope'], 'new_cloud_spend_usd': 0, 'new_paid_api_calls': 0,
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    run = wandb.init(project='stepwise-ms3', entity='bel472-kkr', mode='offline', dir=str(output),
        name=f'diverse-{args.mode}-{len(training)}', group='ms3-writing9-diverse-20261102', config=config,
        settings=wandb.Settings(base_url='https://api.forge.coreweave.com', disable_git=True))
    try:
        y = np.array([[r['labels'][c] for c in CRITERIA] for r in training])
        groups = np.array([r['family'] for r in training])
        if args.mode == 'encoder':
            import torch
            from transformers import AutoModel, AutoConfig, AutoTokenizer
            from .encoder_probe import MODEL, REVISION, extract
            all_rows = training+validation
            cached = {}
            if args.feature_cache:
                old = Path(args.feature_cache)
                meta = json.loads((old/'feature-records.json').read_text())
                if meta['model'] != MODEL or meta['revision'] != REVISION:
                    raise ValueError('Feature cache model differs')
                f = np.load(old/'features.npy')
                cached = {r['id']: (r['digest'], value) for r, value in zip(meta['records'], f)}
            missing = [r for r in all_rows if r['id'] not in cached or cached[r['id']][0] != records_digest([r])]
            if missing:
                torch.set_num_threads(2)
                if args.device=='mps':torch.mps.set_per_process_memory_fraction(.55)
                if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('Registered CUDA worker unavailable')
                c = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=not args.allow_download)
                c.reference_compile = False
                tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=not args.allow_download)
                encoder = AutoModel.from_pretrained(MODEL, revision=REVISION, config=c,
                    dtype=torch.float32, attn_implementation='eager', local_files_only=not args.allow_download).to(args.device).eval()
                encoder.requires_grad_(False)
                values = extract(encoder, tokenizer, missing, args.device)
                cached.update({r['id']: (records_digest([r]), v) for r, v in zip(missing, values)})
                del encoder
                if args.device=='mps':torch.mps.empty_cache()
            features = np.stack([cached[r['id']][1] for r in all_rows])
            if not np.isfinite(features).all():
                raise ValueError('Nonfinite feature extraction')
            np.save(output/'features.npy', features)
            (output/'feature-records.json').write_text(json.dumps({'model': MODEL, 'revision': REVISION,
                'records': [{'id': r['id'], 'digest': records_digest([r])} for r in all_rows]}, indent=2)+'\n')
            inputs = features[:len(training)]
            development = features[len(training):]
            names = ['ridge100', 'ridge1000', 'ridge10000', 'absolute_trees']
            def build(name):
                if name == 'absolute_trees':
                    return MultiOutputRegressor(HistGradientBoostingRegressor(loss='absolute_error',
                        max_iter=100, max_leaf_nodes=7, min_samples_leaf=20, l2_regularization=10,
                        early_stopping=False, random_state=215))
                return make_pipeline(StandardScaler(), Ridge(alpha=float(name[5:]), solver='lsqr', tol=1e-5, max_iter=500))
        else:
            inputs = np.array([text_input(r) for r in training], dtype=object)
            development = [text_input(r) for r in validation]
            names = ['ridge1', 'ridge10', 'ridge100']
            def build(name):
                return Ridge(alpha=float(name[5:]), solver='lsqr', tol=1e-5, max_iter=500)
        oof = {n: np.full_like(y, np.nan) for n in names}
        for fold, (t, v) in enumerate(GroupKFold(3).split(y, groups=groups)):
            if args.mode == 'text':
                vectorizer = make_features()
                x = vectorizer.fit_transform(inputs[t]); z = vectorizer.transform(inputs[v])
            else:
                x, z = inputs[t], inputs[v]
            for name in names:
                estimator = build(name).fit(x, y[t])
                oof[name][v] = estimator.predict(z)
            print(json.dumps({'event': 'diverse_training_cv', 'mode': args.mode, 'fold': fold}), flush=True)
        if not all(np.isfinite(v).all() for v in oof.values()):
            raise ValueError('Incomplete training OOF predictions')
        errors = {n: np.abs(rounded(v)-y).mean(axis=0) for n, v in oof.items()}
        selected = [min(names, key=lambda n: (errors[n][i], names.index(n))) for i in range(4)]
        estimators = {}
        if args.mode == 'text':
            vectorizer = make_features()
            x = vectorizer.fit_transform(inputs); z = vectorizer.transform(development)
            joblib.dump(vectorizer, output/'vectorizer.joblib')
        else:
            x, z = inputs, development
        # Fit all registered heads so the pure Ridge warm-start remains available.
        for name in names:
            estimators[name] = build(name).fit(x, y)
        chosen_values = np.column_stack([estimators[n].predict(z)[:, i] for i, n in enumerate(selected)])
        predictions = [dict(zip(CRITERIA, v.tolist())) for v in rounded(chosen_values)]
        joblib.dump({'heads': estimators, 'selected': selected}, output/'models.joblib')
        np.savez(output/'training-oof.npz', **oof)
        metrics = summarize(validation, predictions)
        medians = {c: statistics.median(r['labels'][c] for r in training) for c in CRITERIA}
        median = summarize(validation, [medians]*len(validation))
        (output/'validation-predictions.json').write_text(json.dumps([
            {'id': r['id'], 'reference': r['labels'], 'prediction': pred}
            for r, pred in zip(validation, predictions)], indent=2)+'\n')
        receipt = {'status': 'completed', **config, 'selected_heads': dict(zip(CRITERIA, selected)),
            'train_cv_mae': {n: dict(zip(CRITERIA, e.tolist())) for n, e in errors.items()},
            'validation': metrics, 'median': median, 'test_evaluated': False,
            'wandb_offline_id': run.id, 'elapsed_seconds': time.monotonic()-started}
        if args.mode == 'encoder':
            ridge_names = [n for n in names if n.startswith('ridge')]
            best = min(ridge_names, key=lambda n: float(errors[n].mean()))
            joblib.dump(estimators[best], output/'head.joblib')
            receipt.update(model=MODEL, revision=REVISION, encoder_frozen=True,
                           alpha=float(best[5:]), pure_ridge_validation=summarize(validation,
                    [dict(zip(CRITERIA, v.tolist())) for v in rounded(estimators[best].predict(z))]))
        (output/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
        run.log({'validation/mae': metrics['selection_mae'], 'validation/family_mae': metrics['equal_family_mae'],
                 'median/mae': median['selection_mae'], 'test/evaluated': False,
                 **{f'validation/{c}/mae': metrics['by_criterion'][c]['mae'] for c in CRITERIA}})
        print(json.dumps({'event': 'diverse_training_completed', 'mode': args.mode,
            'training': len(training), 'validation_mae': metrics['selection_mae'],
            'median_mae': median['selection_mae'], 'selected': selected}), flush=True)
    finally:
        import sys
        run.finish(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    main()
