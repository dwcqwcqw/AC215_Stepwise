from datetime import datetime,timezone
import json

import pytest

from ms3 import scale_gemini as control


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


def setup(tmp_path,monkeypatch):
    root=tmp_path
    for name in ['shared/assessment.py','ms3/bounded_gemini.py','ms3/gemini_budget.py','ms3/scale_gemini.py']:
        p=root/name;p.parent.mkdir(exist_ok=True);p.write_text('frozen unit fixture '+name)
    monkeypatch.setattr(control,'__file__',str(root/'ms3/scale_gemini.py'))
    ref={'files_sha256':{'shared/assessment.py':control.sha(root/'shared/assessment.py')}}
    resume={'updated_control_files_sha256':{k:control.sha(root/k) for k in ['ms3/bounded_gemini.py','ms3/gemini_budget.py']}}
    save(root/'original-comparison-plan.json',ref);save(root/'original-resume-plan.json',resume)
    monkeypatch.setattr(control,'REFERENCE_PLAN_SHA256',control.sha(root/'original-comparison-plan.json'))
    monkeypatch.setattr(control,'REFERENCE_RESUME_SHA256',control.sha(root/'original-resume-plan.json'))
    rows=[{'id':str(i),'family':str(i),'labels':{'TR':6.,'CC':6.,'LR':6.,'GRA':6.}} for i in range(16)]
    (root/'comparison-rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    freeze={'candidate_selected_using_development_only':True,'development_spend_screen_passed':True,
        'actual_encoder_finetune_selected':True,'fresh_records_sha256':control.digest(rows),
        'files_sha256':{'comparison-rows.jsonl':control.sha(root/'comparison-rows.jsonl')}}
    save(root/'candidate-freeze.json',freeze)
    stamp=datetime.now(timezone.utc).isoformat()
    evidence={'jobs':{'reviewed_at_utc':stamp,'scope':'all_project_history','all_terminal':True,
        'regions':['us-central1','us-east1','us-west1'],'compute_allowance_usd':14.825555934444443,
        'historical_api_allowance_usd':12},'balance':{'reviewed_at_utc':stamp,'source':'Google Cloud Billing Credits',
        'daily_operation_reserve_usd':10,'available_credit_usd':19.11,'unbilled_allowance_usd':2,'other_future_allowance_usd':0},
        'completed_control':{'comparison_eligible':True,'valid':32,'api_allowance_usd':7.514112}}
    save(root/'reviewed-budget.json',evidence)
    files={**ref['files_sha256'],**resume['updated_control_files_sha256']}
    files.update({k:control.sha(root/k) for k in ['ms3/scale_gemini.py','comparison-rows.jsonl','candidate-freeze.json']})
    plan={'output_uri':control.OUTPUT_URI,'comparison_records':16,'new_api_cap_usd':4,
        'source_wrapper_sha256':control.sha(control.__file__),'files_sha256':files,
        'candidate_freeze_sha256':control.sha(root/'candidate-freeze.json'),
        'reviewed_budget_sha256':control.sha(root/'reviewed-budget.json')}
    save(root/'fresh-control-plan.json',plan)
    amount=control.budget_review(root,plan)['planned_allowance_with_reserve_usd']-4
    save(root/'comparison-plan.json',{'comparison_records':16,'new_api_cap_usd':4,
        'prior_allowance_usd':amount,'files_sha256':files})
    return root,plan


def test_preflight_verifies_all_funding_and_source_evidence_without_provider_calls(tmp_path,monkeypatch):
    root,plan=setup(tmp_path,monkeypatch)
    monkeypatch.setattr(control.subprocess,'run',lambda *a,**k:pytest.fail('No cloud call is permitted in preflight'))
    _,screen=control.preflight(root)
    assert screen['fresh_control_cap_usd']==4
    (root/'baseline-started.json').write_text('{}')
    with pytest.raises(ValueError,match='already started paid control'):control.preflight(root)


def test_rehashing_a_changed_assessor_cannot_replace_the_unchanged_gemini_control(tmp_path,monkeypatch):
    root,plan=setup(tmp_path,monkeypatch)
    p=root/'shared/assessment.py';p.write_text('changed prompt or retry behavior')
    plan['files_sha256']['shared/assessment.py']=control.sha(p)
    save(root/'fresh-control-plan.json',plan)
    with pytest.raises(ValueError,match='original Gemini assessment'):control.preflight(root)


def test_balance_review_changes_cannot_be_silently_used_for_paid_requests(tmp_path,monkeypatch):
    root,plan=setup(tmp_path,monkeypatch)
    value=json.loads((root/'reviewed-budget.json').read_text());value['balance']['available_credit_usd']=12
    save(root/'reviewed-budget.json',value)
    with pytest.raises(ValueError,match='budget evidence changed'):control.budget_review(root,plan)
