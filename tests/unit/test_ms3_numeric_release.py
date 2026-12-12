import hashlib
import json
import pytest
from ms3.numeric_serving import validate_release


def release(tmp_path):
    files=['receipt.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','head.safetensors']
    for n in files:
        p=tmp_path/n;p.parent.mkdir(exist_ok=True);p.write_text('test fixture')
    quality={'registered_clear_win_target_met':True,'additional_model_comparison_disclosed':True,
             'candidate_model':'Qwen/Qwen3.5-0.8B','records':32,'actual_encoder_finetune_selected':True}
    (tmp_path/'quality-comparison.json').write_text(json.dumps(quality));files.append('quality-comparison.json')
    manifest={'files_sha256':{n:hashlib.sha256((tmp_path/n).read_bytes()).hexdigest() for n in files}}
    (tmp_path/'deployment-manifest.json').write_text(json.dumps(manifest))
    return quality,manifest


def test_release_requires_quality_pass_and_immutable_checkpoint(tmp_path):
    _,_=release(tmp_path);validate_release(tmp_path)
    (tmp_path/'head.safetensors').write_text('tampered')
    with pytest.raises(ValueError,match='differs'):validate_release(tmp_path)


def test_release_cannot_publish_research_control_as_fine_tuned_qwen(tmp_path):
    quality,manifest=release(tmp_path);quality['candidate_model']='answerdotai/ModernBERT-base'
    p=tmp_path/'quality-comparison.json';p.write_text(json.dumps(quality))
    manifest['files_sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path/'deployment-manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='quality gate'):validate_release(tmp_path)


def test_release_preparation_stops_before_copy_when_quality_is_ineligible(tmp_path):
    from ms3.qwen_release import prepare
    root=tmp_path/'experiment';(root/'qwen-comparison').mkdir(parents=True)
    (root/'qwen-comparison/quality-comparison.json').write_text(json.dumps({'deployment_quality_eligible':False}))
    folder=tmp_path/'stage'
    with pytest.raises(ValueError,match='quality gate'):prepare(root,folder)
    assert not folder.exists()
