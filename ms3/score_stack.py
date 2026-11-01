"""Evaluate a fixed numeric stack; no fitting or test-based candidate selection."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .compare import align
from .data import CRITERIA
from .encoder_probe import MODEL, REVISION, extract
from .local_baseline import rounded, text_input
from .optimize import frozen_data
from .train import read_rows
from .validation import records_digest, summarize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_family_interval(rows, candidate, baseline):
    """Resample whole families, retaining the record-weighted estimand."""
    import numpy as np
    groups = defaultdict(list)
    for row, current, previous in zip(rows, candidate, baseline):
        # Positive means the candidate has lower absolute error.
        groups[row['family']].append(sum(
            abs(previous[c]-row['labels'][c])-abs(current[c]-row['labels'][c])
            for c in CRITERIA)/4)
    stats = np.array([(sum(v), len(v)) for v in groups.values()])
    rng = np.random.default_rng(215)
    indices = rng.integers(0, len(stats), size=(20000, len(stats)))
    draws = stats[indices].sum(axis=1)
    values = draws[:, 0]/draws[:, 1]
    return {'unit': 'prompt/essay family', 'families': len(stats),
            'replicates': len(values), 'seed': 215,
            'mae_improvement_95_percent_interval': np.quantile(values, [.025, .975]).tolist(),
            'definition': 'Gemini MAE minus candidate MAE; positive favors candidate'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rows', required=True)
    p.add_argument('--limit', required=True, type=int)
    p.add_argument('--stack', required=True)
    p.add_argument('--text-model', required=True)
    p.add_argument('--encoder-model', required=True)
    p.add_argument('--gemini', help='Cached predictions only; this script makes no API calls')
    p.add_argument('--output', required=True)
    p.add_argument('--historical', action='store_true')
    args = p.parse_args()
    import joblib
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    stack_path = Path(args.stack)/'receipt.json'
    stack = json.loads(stack_path.read_text())
    text_file = Path(args.text_model)/'model.joblib'
    head_file = Path(args.encoder_model)/'head.joblib'
    files = [stack_path, text_file, head_file, Path(__file__)]
    declaration = {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'method': stack['method'], 'encoder_weights': stack['encoder_weights'],
        'candidate_files_sha256': {str(f): sha(f) for f in files},
        'encoder_model': MODEL, 'encoder_revision': REVISION,
        'candidate_selected_on': 'Historical development set; mixture weights from training-family CV',
        'no_further_selection_from_this_comparison': True,
        'test_pool_sha256': sha(args.rows), 'limit': args.limit,
        'historical_test_reuse': args.historical,
        'metric': 'Four equally weighted absolute band errors; same records and labels',
        'new_cloud_spend_usd': 0, 'new_paid_api_calls': 0,
    }
    # Persist before predicting or opening cached Gemini outputs.
    (root/'candidate-freeze.json').write_text(json.dumps(declaration, indent=2)+'\n')
    rows = read_rows(args.rows, args.limit)
    if len(rows) != args.limit:
        raise ValueError('Incomplete requested benchmark')
    _, training, _, _ = frozen_data('runtime/ms3/subset-data', json.load(open('ms3/finetune-4b.json')))
    if records_digest(training) != stack['training_records_sha256']:
        raise ValueError('Training data changed')
    if {r['family'] for r in rows} & {r['family'] for r in training}:
        raise ValueError('Training/test family overlap')
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(.55)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    config.reference_compile = False
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, config=config,
        dtype=torch.float32, attn_implementation='eager', local_files_only=True).to('mps').eval()
    model.requires_grad_(False)
    features = extract(model, tokenizer, rows, 'mps')
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite encoder output')
    text = joblib.load(text_file)
    a = text['model'].predict(text['features'].transform([text_input(r) for r in rows]))
    b = joblib.load(head_file).predict(features)
    weights = np.array([stack['encoder_weights'][c] for c in CRITERIA])
    predictions = [dict(zip(CRITERIA, v.tolist())) for v in rounded((1-weights)*a+weights*b)]
    np.save(root/'features.npy', features)
    history = [{'id': r['id'], 'reference': r['labels'], 'prediction': s}
               for r, s in zip(rows, predictions)]
    (root/'predictions.json').write_text(json.dumps(history, indent=2, allow_nan=False)+'\n')
    result = {'records': len(rows), 'records_sha256': records_digest(rows),
        'candidate': summarize(rows, predictions),
        'scope': 'Writing9 site-label agreement; not independent examiner accuracy',
        'historical_test_reuse': args.historical, 'new_paid_api_calls': 0,
        'new_cloud_spend_usd': 0}
    if args.gemini:
        other = align(rows, json.loads(Path(args.gemini).read_text()))
        previous = [r['prediction'] for r in other]
        result['gemini'] = summarize(rows, previous)
        if result['gemini']['valid'] != len(rows):
            raise ValueError('Cannot use partial Gemini benchmark')
        result['gemini_predictions_sha256'] = sha(args.gemini)
        result['mae_improvement_vs_gemini'] = result['gemini']['selection_mae']-result['candidate']['selection_mae']
        result['paired_family_bootstrap'] = paired_family_interval(rows, predictions, previous)
    if any(sha(f) != declaration['candidate_files_sha256'][str(f)] for f in files):
        raise ValueError('Candidate changed during evaluation')
    (root/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'event': 'fixed_candidate_evaluated', 'mae': result['candidate']['selection_mae'],
        'improvement_vs_gemini': result.get('mae_improvement_vs_gemini'),
        'interval': result.get('paired_family_bootstrap')}), flush=True)


if __name__ == '__main__':
    main()
