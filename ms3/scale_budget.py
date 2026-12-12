"""Fail-closed spending screen for a possible fresh Writing9 control, never an API caller."""
from datetime import datetime,timezone
import math


def finite_nonnegative(value,name):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise ValueError('Invalid budget amount: '+name)
    return float(value)


def fresh(timestamp,now):
    parsed=datetime.fromisoformat(timestamp)
    if parsed.tzinfo is None:raise ValueError('Budget evidence requires a timezone')
    age=(now-parsed).total_seconds()
    if not 0<=age<=7200:raise ValueError('Budget evidence must be from the last two hours')


def review(plan,job_review,balance_review,completed_control,now=None):
    """Review supplied evidence; collection/verification of real cloud state is separate.

    No balance is fetched or inferred here. Unknown provider costs remain reserved.
    Calling this function cannot start a paid request or grant account permissions.
    """
    now=now or datetime.now(timezone.utc)
    fresh(job_review['reviewed_at_utc'],now)
    fresh(balance_review['reviewed_at_utc'],now)
    if (job_review['scope']!='all_project_history' or job_review['all_terminal'] is not True
        or set(job_review['regions'])!={'us-central1','us-east1','us-west1'}):
        raise ValueError('Require a complete all-history, three-region closed-job review')
    if balance_review['source']!='Google Cloud Billing Credits':
        raise ValueError('Actual remaining cloud credits are required')
    if completed_control.get('comparison_eligible') is not True or completed_control['valid']!=32:
        raise ValueError('Retain the completed original32-row control and its spending')
    cap=finite_nonnegative(plan['potential_future_baseline_cap_usd'],'fresh control cap')
    compute=finite_nonnegative(job_review['compute_allowance_usd'],'historical compute')
    historical=finite_nonnegative(job_review['historical_api_allowance_usd'],'historical API')
    previous=finite_nonnegative(completed_control['api_allowance_usd'],'completed control')
    reserve=finite_nonnegative(balance_review['daily_operation_reserve_usd'],'daily reserve')
    available=finite_nonnegative(balance_review['available_credit_usd'],'available credits')
    unbilled=finite_nonnegative(balance_review['unbilled_allowance_usd'],'unbilled provider costs')
    other=finite_nonnegative(balance_review['other_future_allowance_usd'],'other planned costs')
    if not 0<cap<=4 or historical<12 or previous<7.514112 or compute<14.825555934444443 or reserve<10:
        raise ValueError('Cannot reset previous spending or reduce the daily reserve')
    planned=compute+historical+previous+cap+reserve+other
    remaining=available-unbilled-cap-other
    # One additional dollar remains unallocated under the user cumulative50cap.
    if planned>49 or remaining<reserve:
        raise ValueError('Insufficient cumulative budget or daily operating credits')
    return {'budget_screen_passed':True,'cumulative_cap_usd':50,
        'planned_allowance_with_reserve_usd':planned,'fresh_control_cap_usd':cap,
        'remaining_credit_after_reserved_costs_usd':remaining,
        'daily_operation_reserve_usd':reserve,'is_invoice':False,
        'requires_verified_underlying_cloud_evidence':True}
