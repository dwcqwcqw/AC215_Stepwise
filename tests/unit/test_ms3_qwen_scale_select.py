import json

import pytest

from ms3 import qwen_scale_select as selection
from ms3.data import CRITERIA
from ms3.validation import records_digest


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def prepare(tmp_path,monkeypatch,mae):
    monkeypatch.chdir(tmp_path)
    root=tmp_path/'scale';old=tmp_path/'runtime/ms3/writing9-diverse-20261102'
    rows=[{'id':str(i),'family':str(i),'prompt':'Question','essay':'Essay',
           'labels':dict.fromkeys(CRITERIA,6.)} for i in range(16)]
    def metrics(value):
        return {'selection_mae':value,'completion_rate':1,
            'by_criterion':{c:{'mae':value} for c in CRITERIA},
            'prediction_distribution':{c:{'dominant_fraction_valid':.5} for c in CRITERIA}}
    root.mkdir();(root/'comparison-rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    write(root/'scale-plan.json',{'training_records_sha256':'train4096','development_records_sha256':'dev256',
        'primary_fresh_test':{'records_sha256':records_digest(rows)}})
    receipt={'status':'completed','training_essays':4096,'training_records_sha256':'train4096',
        'validation_records_sha256':'dev256','validation':metrics(mae)}
    write(root/'frozen-4096/receipt.json',receipt)
    (root/'frozen-4096/models.joblib').write_bytes(b'fixture-model')
    write(root/'finetune-4096/failure.json',{'error_type':'FixtureFailure'})
    (old/'comparison').mkdir(parents=True)
    (old/'comparison/comparison-rows.jsonl').write_text(json.dumps({**rows[0],'id':'old','family':'old'})+'\n')
    write(old/'qwen-comparison/candidate-freeze.json',{'selected':{'name':'prior'}})
    write(old/'qwen-comparison/development-diagnostics.json',{'prior':{'validation':metrics(1.29248046875)}})
    return root,rows


@pytest.mark.parametrize('mae,spend_screen',[(1.20,True),(1.28,False)])
def test_development_screen_preserves_unseen_predictions_and_rejects_tampering(tmp_path,monkeypatch,mae,spend_screen):
    root,rows=prepare(tmp_path,monkeypatch,mae)
    selection.freeze(root)
    frozen,loaded=selection.load_freeze(root)
    assert loaded==rows
    assert frozen['development_spend_screen_passed'] is spend_screen
    assert not frozen['actual_encoder_finetune_selected']
    assert not (root/'comparison/candidate-predictions.json').exists()
    (root/'frozen-4096/models.joblib').write_bytes(b'changed-after-freeze')
    with pytest.raises(ValueError,match='candidate or inputs changed'):selection.load_freeze(root)


def test_scale_adapter_cannot_claim_different_training_data(tmp_path,monkeypatch):
    root,_=prepare(tmp_path,monkeypatch,1.2)
    (root/'finetune-4096/failure.json').unlink()
    write(root/'finetune-4096/receipt.json',{'status':'completed','frozen_source':str(root/'selected-head-4096'),
        'training_records_sha256':'wrong-training-data','validation_records_sha256':'dev256',
        'source_sha256':selection.sha(selection.Path(selection.__file__).with_name('qwen_numeric.py'))})
    with pytest.raises(ValueError,match='source or warm-start data differs'):selection.freeze(root)
    assert not (root/'comparison/candidate-freeze.json').exists()
