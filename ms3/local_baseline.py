"""Bounded CPU baseline: training-family CV only, no cloud or paid API calls."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from .data import CRITERIA
from .optimize import frozen_data
from .validation import records_digest, summarize


def text_input(row):
    # Deliberately exclude every score, ID, site feedback and family identifier.
    return 'Question:\n' + row['prompt'] + '\n\nEssay:\n' + row['essay']


def rounded(values):
    import numpy as np
    if not np.isfinite(values).all():
        raise ValueError('Cannot round nonfinite numeric scores')
    return np.floor(np.clip(values, 0, 9) * 2 + .5) / 2


def make_features():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                max_features=12000, sublinear_tf=True)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2,
                                max_features=25000, sublinear_tf=True)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='runtime/ms3/subset-data')
    parser.add_argument('--config', default='ms3/finetune-4b.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import numpy as np
    import sklearn
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    import joblib

    started = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(args.config).read_text())
    _, training, validation, _ = frozen_data(args.data, config)
    groups = [r['family'] for r in training]
    if len(set(groups)) < 3:
        raise ValueError('Need at least three training families')
    inputs = np.array([text_input(r) for r in training], dtype=object)
    targets = np.array([[r['labels'][c] for c in CRITERIA] for r in training])
    alphas = (1., 10., 100.)
    oof = {a: np.full_like(targets, np.nan) for a in alphas}
    for fold, (train_ids, valid_ids) in enumerate(GroupKFold(n_splits=3).split(inputs, groups=groups)):
        if set(np.array(groups)[train_ids]) & set(np.array(groups)[valid_ids]):
            raise ValueError('Training CV family leakage')
        features = make_features()
        x = features.fit_transform(inputs[train_ids])
        v = features.transform(inputs[valid_ids])
        for alpha in alphas:
            model = Ridge(alpha=alpha, solver='lsqr', tol=1e-5, max_iter=500)
            model.fit(x, targets[train_ids])
            oof[alpha][valid_ids] = model.predict(v)
        print(json.dumps({'event': 'training_cv_fold', 'fold': fold,
                          'train': len(train_ids), 'validation': len(valid_ids)}), flush=True)
    scores = {a: float(np.mean(np.abs(rounded(p) - targets))) for a, p in oof.items()}
    if not all(np.isfinite(v) for v in scores.values()):
        raise ValueError('Incomplete CV predictions')
    best = min(alphas, key=lambda a: (scores[a], -a))
    features = make_features()
    x = features.fit_transform(inputs)
    model = Ridge(alpha=best, solver='lsqr', tol=1e-5, max_iter=500).fit(x, targets)
    joblib.dump({'features': features, 'model': model, 'criteria': CRITERIA}, output / 'model.joblib')
    # Only now evaluate the historical development set; it never selects alpha.
    values = rounded(model.predict(features.transform([text_input(r) for r in validation])))
    predictions = [dict(zip(CRITERIA, v.tolist())) for v in values]
    metrics = summarize(validation, predictions)
    medians = {c: statistics.median(r['labels'][c] for r in training) for c in CRITERIA}
    history = [{'id': r['id'], 'reference': r['labels'], 'prediction': p}
               for r, p in zip(validation, predictions)]
    (output / 'validation-predictions.json').write_text(json.dumps(history, indent=2) + '\n')
    result = {'status': 'completed', 'method': 'TF-IDF word+char / four-output Ridge',
        'training_records': len(training), 'training_families': len(set(groups)),
        'validation_records': len(validation), 'alpha': best,
        'train_family_cv_mae': scores, 'hyperparameters_selected_on': 'training-family 3-fold CV only',
        'training_records_sha256': records_digest(training),
        'validation_records_sha256': records_digest(validation),
        'validation': metrics, 'median': summarize(validation, [medians] * len(validation)),
        'equal_four_trait_predictions': sum(len(set(p.values())) == 1 for p in predictions),
        'sklearn_version': sklearn.__version__, 'elapsed_seconds': time.monotonic() - started,
        'new_cloud_spend_usd': 0, 'new_paid_api_calls': 0, 'test_evaluated': False,
        'scope': 'Historical development agreement with unverified site labels, not examiner accuracy',
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'event': 'local_baseline_completed', 'alpha': best,
        'validation_mae': metrics['selection_mae'],
        'median_mae': result['median']['selection_mae'],
        'elapsed_seconds': result['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
