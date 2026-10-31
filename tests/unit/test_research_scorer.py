import pytest
from fastapi.testclient import TestClient
from services.api.main import app
from shared.research_scorer import validate_scores, ResearchModelUnavailable, ResearchInputTooLong, load_model


@pytest.mark.parametrize('scores',[
    {'TR': True, 'CC': 6, 'LR': 6, 'GRA': 6},
    {'TR': float('nan'), 'CC': 6, 'LR': 6, 'GRA': 6},
    {'TR': 10, 'CC': 6, 'LR': 6, 'GRA': 6},
    {'TR': 6, 'CC': 6, 'LR': 6},
])
def test_invalid_research_predictions_never_become_scores(scores):
    with pytest.raises(ResearchModelUnavailable):
        validate_scores(scores)


def test_untrained_artifacts_do_not_load_or_return_predictions(tmp_path, monkeypatch):
    monkeypatch.setenv('MS3_MODEL_DIR',str(tmp_path))
    load_model.cache_clear()
    response = TestClient(app).post('/api/research-score',json={
        'prompt':'Should public transport receive more public funding?',
        'essay':'Public transport improves access to work and education.'})
    assert response.status_code == 503
    assert 'not installed' in response.json()['detail']


def test_research_endpoint_preserves_model_receipt(monkeypatch):
    import services.api.main as api
    monkeypatch.setattr(api,'research_score',lambda prompt,essay:{
        'mode':'trained_research_scorer','scores':dict(TR=5,CC=6,LR=5,GRA=6),
        'training_run_id':'test-run','notice':'Research model; not examiner-calibrated.'})
    response = TestClient(app).post('/api/research-score',json={
        'prompt':'Should public transport receive more public funding?',
        'essay':'Public transport improves access to work and education.'})
    assert response.status_code == 200
    assert response.json()['training_run_id'] == 'test-run'
    assert response.headers['x-request-id']


def test_context_limit_is_input_error(monkeypatch):
    import services.api.main as api
    def too_long(prompt,essay):
        raise ResearchInputTooLong('Research context limit exceeded')
    monkeypatch.setattr(api,'research_score',too_long)
    response = TestClient(app).post('/api/research-score',json={
        'prompt':'Should public transport receive more public funding?', 'essay':'Example essay.'})
    assert response.status_code == 422
