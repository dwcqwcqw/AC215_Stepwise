from datetime import datetime, timedelta, timezone
import pytest
from ms3.launch_optimization import check_budget, prior_cost


def review(allowance=25):
    return dict(reviewed_at=datetime.now(timezone.utc).isoformat(), budget_usd=50,
                billing_view_checked=True, prior_spend_allowance_usd=allowance)


def test_insufficient_stale_or_unchecked_budget_rejects_before_submission():
    assert check_budget(review(), 9)['maximum_planned_total_usd'] == 38
    with pytest.raises(ValueError, match='Insufficient'):
        check_budget(review(40), 9)
    stale = review(); stale['reviewed_at'] = (datetime.now(timezone.utc)-timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match='12 hours'):
        check_budget(stale, 9)
    unchecked = review(); unchecked['billing_view_checked'] = False
    with pytest.raises(ValueError, match='checked billing'):
        check_budget(unchecked, 9)
    with pytest.raises(ValueError, match='finite'):
        check_budget(review(float('nan')), 9)


def test_prior_ledger_includes_failed_jobs_and_rejects_active_jobs():
    job = dict(name='job', state='JOB_STATE_FAILED', startTime='2026-11-01T00:00:00Z',
        endTime='2026-11-01T00:30:00Z', jobSpec={'workerPoolSpecs':[
            {'replicaCount':'1','machineSpec':{'acceleratorType':'NVIDIA_TESLA_A100'}}]})
    assert prior_cost([job])[0] == 5
    job['state'] = 'JOB_STATE_RUNNING'
    with pytest.raises(ValueError, match='still active'):
        prior_cost([job])
