import json
from ms3.qwen_evaluate import freeze


def test_selected_step_zero_uses_saved_adapter_format_without_claiming_fine_tuning(tmp_path,monkeypatch):
    frozen=tmp_path/'qwen-numeric-1024';fine=tmp_path/'qwen-numeric-1024-finetune'
    frozen.mkdir();fine.mkdir();(fine/'adapter').mkdir();(tmp_path/'comparison').mkdir()
    def metrics(mae):return {'selection_mae':mae,'completion_rate':1,'prediction_distribution':{c:{'dominant_fraction_valid':.5} for c in ['TR','CC','LR','GRA']}}
    from ms3 import qwen_evaluate
    monkeypatch.setattr(qwen_evaluate,'fine_diagnostics',lambda *args:(metrics(1.2),False,{}))
    (frozen/'receipt.json').write_text(json.dumps({'status':'completed','validation':metrics(1.3)}))
    (fine/'receipt.json').write_text(json.dumps({'status':'completed','best':{'step':0,'mae':1.2},'actual_encoder_finetune_selected':False,'frozen_source':str(frozen)}))
    for p in [fine/'adapter/adapter_config.json',fine/'adapter/adapter_model.safetensors',fine/'head.safetensors',frozen/'head.joblib']:
        p.write_bytes(b'unit-test-fixture')
    (tmp_path/'comparison/candidate-freeze.json').write_text(json.dumps({'comparison_records_sha256':'fixed-record-hash'}))
    for name in ['qwen-numeric-1024-selected-finetune','qwen-numeric-1024-lr2e-4-finetune']:
        extra=tmp_path/name;extra.mkdir();(extra/'failure.json').write_text('{}')
    freeze(tmp_path)
    result=json.loads((tmp_path/'qwen-comparison/candidate-freeze.json').read_text())
    assert result['selected']['name']==fine.name
    assert not result['actual_encoder_finetune_selected']
    assert 'qwen-numeric-1024-finetune/adapter/adapter_model.safetensors' in result['files_sha256']
    assert 'qwen-numeric-1024/models.joblib' not in result['files_sha256']
