import pytest
from ms3.gemini_budget import AttemptBudget, BudgetExhausted


def test_failed_requests_keep_reserved_cost_and_stop_before_spending_cap(tmp_path):
    b = AttemptBudget(.15, tmp_path/'budget.json')
    body = {'generationConfig': {'maxOutputTokens':16384}}
    i = b.reserve('gemini-3.8-flash', body)
    b.settle(i)
    with pytest.raises(BudgetExhausted):
        b.reserve('gemini-3.8-flash', body)
    assert len(b.records) == 1


def test_success_releases_only_documented_unused_reserve(tmp_path):
    b = AttemptBudget(.15, tmp_path/'budget.json')
    body = {'generationConfig': {'maxOutputTokens':16384}}
    i = b.reserve('gemini-3.8-flash', body)
    b.settle(i, {'promptTokenCount':100,'totalTokenCount':400,'candidatesTokenCount':200,'thoughtsTokenCount':100})
    assert b.records[0]['charged_allowance_usd'] == pytest.approx(.0024)
    b.reserve('gemini-3.8-flash', body)
    with pytest.raises(ValueError, match='already settled'):
        b.settle(i)


def test_unreviewed_model_cannot_trigger_a_paid_request(tmp_path):
    b = AttemptBudget(5, tmp_path/'budget.json')
    with pytest.raises(ValueError, match='Unreviewed model'):
        b.reserve('unknown-model', {'generationConfig':{'maxOutputTokens':100}})
    assert not b.records


def test_resume_preserves_failed_and_interrupted_allowances(tmp_path):
    path=tmp_path/'ledger.json'
    b=AttemptBudget(5,path)
    i=b.reserve('gemini-3.8-flash',{'generationConfig':{'maxOutputTokens':16384}})
    b.settle(i)
    b.reserve('gemini-3.5-flash',{'generationConfig':{'maxOutputTokens':16384}})
    original=sum(r['charged_allowance_usd'] for r in b.records)
    with pytest.raises(ValueError,match='never reset'):
        AttemptBudget(8,path)
    resumed=AttemptBudget(8,path,resume=True)
    assert sum(r['charged_allowance_usd'] for r in resumed.records)==original
    assert resumed.records[1]['status']=='interrupted_full_reservation_retained'
    assert len(resumed.records)==2
