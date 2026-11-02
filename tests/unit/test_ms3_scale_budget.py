from copy import deepcopy
from datetime import datetime,timezone

import pytest

from ms3.scale_budget import review


def evidence():
    stamp='2026-11-03T01:00:00+00:00'
    return ({'potential_future_baseline_cap_usd':4},
        {'reviewed_at_utc':stamp,'scope':'all_project_history','all_terminal':True,
         'regions':['us-central1','us-east1','us-west1'],
         'compute_allowance_usd':14.825555934444443,'historical_api_allowance_usd':12},
        {'reviewed_at_utc':stamp,'source':'Google Cloud Billing Credits',
         'daily_operation_reserve_usd':10,'available_credit_usd':19.11,
         'unbilled_allowance_usd':2,'other_future_allowance_usd':0},
        {'comparison_eligible':True,'valid':32,'api_allowance_usd':7.514112})


NOW=datetime(2026,11,3,1,30,tzinfo=timezone.utc)


def test_budget_retains_both_previous_control_spend_and_daily_funds():
    result=review(*evidence(),now=NOW)
    assert result['planned_allowance_with_reserve_usd']==pytest.approx(48.33966793444444)
    assert result['remaining_credit_after_reserved_costs_usd']==pytest.approx(13.11)
    assert result['requires_verified_underlying_cloud_evidence']


@pytest.mark.parametrize('change',[
    ('old_timestamp',),('missing_region',),('open_job',),('history_reset',),
    ('credit_low',),('unbilled_high',),('reserve_reduced',),('nonfinite',),('cap_increased',)])
def test_guard_rejects_stale_incomplete_or_unfunded_reviews(change):
    plan,jobs,balance,previous=deepcopy(evidence())
    name=change[0]
    if name=='old_timestamp':balance['reviewed_at_utc']='2026-11-02T01:00:00+00:00'
    elif name=='missing_region':jobs['regions'].pop()
    elif name=='open_job':jobs['all_terminal']=False
    elif name=='history_reset':previous['api_allowance_usd']=0
    elif name=='credit_low':balance['available_credit_usd']=12
    elif name=='unbilled_high':balance['unbilled_allowance_usd']=7.514112
    elif name=='reserve_reduced':balance['daily_operation_reserve_usd']=5
    elif name=='nonfinite':balance['available_credit_usd']=float('nan')
    elif name=='cap_increased':plan['potential_future_baseline_cap_usd']=8
    with pytest.raises(ValueError):review(plan,jobs,balance,previous,now=NOW)
