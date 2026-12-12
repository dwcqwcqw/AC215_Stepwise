"""Guarantee separation, bounded output, and fail-closed promotion."""
import json
import hashlib
import pytest
from scripts.ms5_train import preprocess, fit, evaluate
from shared import calibration


def row(n):
    return dict(family=f'{n:08x}'+'1'*56, essay_sha256=f'{n:064x}', scores=[6]*4, labels=[7]*4)


def test_partitions_and_bounded_prediction():
    fit_rows, held_out = preprocess([row(1), row(3)], set())
    assert len(fit_rows) == len(held_out) == 1
    model = fit(fit_rows)
    assert evaluate(held_out, model)['mae'] == 0
    assert calibration.apply([0, 1, 8.5, 9], [[1, 4]]*4) == [1, 2, 9, 9]


@pytest.mark.parametrize('bad', [
    dict(family=row(1)['family']), dict(essay_sha256=row(1)['essay_sha256']),
    dict(scores=[6]*3), dict(labels=[True]*4), dict(scores=[float('nan')]*4),
    dict(labels=[9.5]*4), dict(family='corrupt')
])
def test_reject_duplicate_or_bad_row(bad):
    with pytest.raises(ValueError):
        preprocess([row(1), {**row(2), **bad}], set())


def test_exclude_prior_prompts():
    with pytest.raises(ValueError):
        preprocess([row(3)], {row(3)['family']})


@pytest.fixture
def candidate():
    return dict(checkpoint=calibration.CHECKPOINT, criteria=list(calibration.CODES),
                fit_n=256, eval_n=128, coefficients=[[1, 0]]*4,
                metrics=dict(mae=1., mae_by_criterion=[1.]*4, baseline_mae=1.1))


def test_artifact_hash(candidate, tmp_path, monkeypatch):
    file = tmp_path/'model.json'
    file.write_text(json.dumps(candidate))
    monkeypatch.setenv('STEPWISE_CALIBRATION', str(file))
    monkeypatch.setenv('STEPWISE_CALIBRATION_SHA256', hashlib.sha256(file.read_bytes()).hexdigest())
    calibration.load.cache_clear()
    assert calibration.load() == candidate
    calibration.load.cache_clear()
    file.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        calibration.load()


@pytest.mark.parametrize('change', [dict(eval_n=127), dict(checkpoint='other'),
    dict(coefficients=[[float('nan'), 2]]*4),
    dict(metrics=dict(mae=1.25, mae_by_criterion=[1.25]*4, baseline_mae=1.4)),
    dict(metrics=dict(mae=1., mae_by_criterion=[1.]*4, baseline_mae=.9)),
    dict(metrics=dict(mae=1., mae_by_criterion=[0, 2, 1, 1], baseline_mae=1.1))])
def test_quality_gate_rejects(candidate, change):
    with pytest.raises(ValueError, match='rejected'):
        calibration.validate({**candidate, **change})
