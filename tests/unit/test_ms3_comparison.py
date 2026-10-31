import pytest

from ms3.compare import align, summarize


def fixture():
    labels = dict(TR=6, CC=6, LR=6, GRA=6)
    rows = [dict(id='a', labels=labels, family='one'), dict(id='b', labels=labels, family='two')]
    predictions = [dict(id='b', reference=labels, prediction=None),
                   dict(id='a', reference=labels, prediction=dict(TR=7, CC=7, LR=7, GRA=7))]
    return rows, predictions


def test_pairing_reorders_and_preserves_failed_predictions():
    rows, predictions = fixture()
    assert [r['id'] for r in align(rows, predictions)] == ['a', 'b']
    result = summarize(rows, predictions)
    assert result['total'] == 2 and result['valid'] == 1
    assert result['completion_rate'] == .5
    assert result['family_balanced']['families'] == 2
    assert result['family_balanced']['families_with_valid_predictions'] == 1


def test_pairing_rejects_dropped_duplicate_or_changed_references():
    rows, predictions = fixture()
    for invalid in [predictions[:1], [predictions[0], predictions[0]],
                    [predictions[0], {**predictions[1], 'reference': dict(TR=5, CC=6, LR=6, GRA=6)}]]:
        with pytest.raises(ValueError):
            align(rows, invalid)
