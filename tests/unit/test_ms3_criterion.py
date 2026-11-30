from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from ms3.criterion_scoring import messages, parse_score, diagnostics
from ms3.launch_criterion import bootstrap, budget, FILES
from ms3.criterion_job import run_training_child


@pytest.mark.parametrize('text', [
    '{"score":true}', '{"score":null}', '{"score":NaN}', '{"score":10}',
    '{"score":-1}', '{"score":6.2}', '[6]', '{"score":6,"TR":7}', '6', ''])
def test_scalar_parser_rejects_invalid_or_ambiguous_outputs(text):
    assert parse_score(text) is None


def test_inputs_are_invariant_to_all_target_scores():
    row={'prompt':'A question', 'essay':'Original errors stay here.', 'labels':dict(TR=4,CC=5,LR=6,GRA=7)}
    changed={**row,'labels':dict(TR=9,CC=9,LR=9,GRA=9)}
    for c in row['labels']:
        assert messages(row,c)==messages(changed,c)
    assert parse_score('{"score":6.5}')==6.5
    assert messages(row,'TR')!=messages(row,'GRA')


def test_cross_trait_alarm_uses_reference_disagreement():
    rows=[{'labels':dict(TR=4,CC=6,LR=7,GRA=8)}, {'labels':dict.fromkeys(('TR','CC','LR','GRA'),6)}]
    result=diagnostics(rows,[dict.fromkeys(('TR','CC','LR','GRA'),6),None])
    assert result['reference_identical_four_traits']==1
    assert result['identical_predictions_on_unequal_reference_rows']==1
    assert result['valid']==1


def test_criterion_budget_does_not_reset_when_accounts_change():
    review=dict(reviewed_at=datetime.now(timezone.utc).isoformat(),budget_usd=50,
                billing_view_checked=True,prior_spend_allowance_usd=35)
    assert budget(review,19)['maximum_planned_total_usd']==41
    with pytest.raises(ValueError,match='Insufficient'):
        budget({**review,'prior_spend_allowance_usd':45},19)
    with pytest.raises(ValueError,match='finite'):
        budget({**review,'prior_spend_allowance_usd':float('nan')},19)
    with pytest.raises(ValueError,match='fresh'):
        budget({**review,'reviewed_at':(datetime.now(timezone.utc)-timedelta(hours=7)).isoformat()},19)


def test_actual_overlay_bootstrap_enforces_source_hash_and_child_import_path(tmp_path,monkeypatch):
    source=Path('ms3').resolve()  # noqa: F841 -- unused; check whether this test should use the source path
    raw={name:('# fixture '+name+'\n').encode() for name in FILES}
    hashes={name:hashlib.sha256(value).hexdigest() for name,value in raw.items()}
    config={'run_name':'fixture'}
    captured={}
    argv,path=sys.argv,list(sys.path)
    monkeypatch.setenv('PYTHONPATH','existing')
    def worker(module,run_name):
        captured['module']=module
        captured['config']=json.loads(Path(sys.argv[2]).read_text())
        captured['root']=Path(sys.path[0])
        assert os.environ['PYTHONPATH'].startswith(str(captured['root'])+os.pathsep)
        assert all((captured['root']/'ms3'/name).read_bytes()==value for name,value in raw.items())
    try:
        with patch('urllib.request.urlopen',side_effect=AssertionError('No remote source download')),patch('runpy.run_module',side_effect=worker):
            exec(bootstrap(config,'a'*40,hashes,'gs://fixture/run',raw),{})
        assert captured['module']=='ms3.criterion_job' and captured['config']==config
        bad=dict(hashes);bad[FILES[0]]='0'*64
        with pytest.raises(ValueError,match='Source digest'):
            exec(bootstrap(config,'a'*40,bad,'gs://fixture/run',raw),{})
    finally:
        import shutil
        if 'root' in captured:
            shutil.rmtree(captured['root'])
        sys.argv=argv
        sys.path[:]=path


def test_real_training_child_uses_overlay_before_old_cwd_package(tmp_path,monkeypatch):
    import ms3.criterion_job as module
    old=tmp_path/'old'
    overlay=tmp_path/'overlay'
    for root in (old,overlay):
        (root/'ms3').mkdir(parents=True)
        (root/'ms3'/'__init__.py').write_text('')
    (overlay/'ms3'/'base.json').write_text('{"pinned":true}')
    config=overlay/'config.json'
    config.write_text('{"base_config":"ms3/base.json"}')
    output=tmp_path/'receipt.json'
    (overlay/'ms3'/'criterion_train.py').write_text(
        'import argparse,json,pathlib\n'
        'p=argparse.ArgumentParser();p.add_argument("--data");p.add_argument("--output");p.add_argument("--config")\n'
        'a=p.parse_args();c=json.loads(pathlib.Path(a.config).read_text())\n'
        'base=json.loads(pathlib.Path(c["base_config"]).read_text())\n'
        'pathlib.Path(a.output).write_text(json.dumps({"data":a.data,"base":base,"module":__file__}))\n')
    monkeypatch.chdir(old)
    monkeypatch.setenv('PYTHONPATH',str(overlay))
    monkeypatch.setattr(module,'__file__',str(overlay/'ms3'/'criterion_job.py'))
    result=run_training_child(tmp_path/'data',output,config,30)
    assert result.returncode==0
    receipt=json.loads(output.read_text())
    assert receipt['base']=={'pinned':True}
    assert Path(receipt['module']).is_relative_to(overlay)
