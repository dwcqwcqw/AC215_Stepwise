"""Combine training-CV-selected per-trait Ridge rows into one equivalent neural warm start."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def combine(heads,selected):
    import numpy as np
    if len(selected)!=4:raise ValueError('Four selected criterion heads required')
    result=deepcopy(heads[selected[0]])
    scale=result.named_steps['standardscaler']
    for name in selected:
        other=heads[name].named_steps['standardscaler']
        if not np.array_equal(scale.mean_,other.mean_) or not np.array_equal(scale.scale_,other.scale_):
            raise ValueError('Selected heads use different feature scaling; cannot combine coefficients')
    result.named_steps['ridge'].coef_=np.stack([heads[name].named_steps['ridge'].coef_[i] for i,name in enumerate(selected)])
    result.named_steps['ridge'].intercept_=np.array([heads[name].named_steps['ridge'].intercept_[i] for i,name in enumerate(selected)])
    return result


def main():
    import joblib
    import numpy as np
    from .local_baseline import rounded
    from .data import CRITERIA
    from .validation import summarize
    from .writing9_diverse import load_rows
    root=Path('runtime/ms3/writing9-diverse-20261102')
    original=root/'qwen-numeric-1024';output=root/'qwen-numeric-1024-selected-head'
    output.mkdir(exist_ok=False)
    receipt=json.loads((original/'receipt.json').read_text())
    models=joblib.load(original/'models.joblib')
    head=combine(models['heads'],models['selected'])
    features=np.load(original/'features.npy');development=features[receipt['training_essays']:]
    expected=np.column_stack([models['heads'][a].predict(development)[:,i] for i,a in enumerate(models['selected'])])
    actual=head.predict(development)
    difference=float(np.abs(actual-expected).max())
    if difference>1e-5 or not np.array_equal(rounded(actual),rounded(expected)):
        raise ValueError('Combined head does not reproduce selected per-trait predictions')
    metrics=summarize(load_rows(root/'data/validation.jsonl'),[dict(zip(CRITERIA,v.tolist())) for v in rounded(actual)])
    if metrics['selection_mae']!=receipt['validation']['selection_mae']:raise ValueError('Combined warm-start validation changed')
    joblib.dump(head,output/'head.joblib')
    (output/'features.npy').symlink_to('../qwen-numeric-1024/features.npy')
    receipt.update(validation=metrics,head_initialization='Training-CV-selected coefficient row for each criterion',
        head_combination_maximum_difference=difference,
        parent_receipt_sha256=hashlib.sha256((original/'receipt.json').read_bytes()).hexdigest(),
        head_combination_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'event':'selected_qwen_heads_combined','maximum_difference':difference,'validation_mae':metrics['selection_mae']}),flush=True)


if __name__=='__main__':main()
