"""Exercise real API routing, providers' integration and NDJSON framing."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services.api.main import app
from tests.support.product import FAILURE_MARKER, install


@pytest.fixture
def client(monkeypatch):
    install(monkeypatch)
    with TestClient(app) as http:
        yield http


@pytest.fixture
def sample():
    path = Path(__file__).resolve().parents[2] / "data/ms3/demo-request.json"
    return json.loads(path.read_text())


def stream(client, path, payload):
    with client.stream("POST", path, json=payload) as response:
        assert response.status_code == 200
        assert "ndjson" in response.headers["content-type"]
        assert response.headers["x-request-id"]
        assert "no-store" in response.headers["cache-control"]
        events = [json.loads(line) for line in response.iter_lines()]
    assert any(event["type"] == "progress" for event in events)
    assert sum(event["type"] in {"result", "error"} for event in events) == 1
    return events[-1]


def test_original_and_reference_essay_share_the_http_contract(client, sample):
    ready = client.get("/ready")
    assert ready.json()["points"] == 359
    assert ready.json()["scorer"]["scorer_format"] == "modernbert-moe-v1"
    score = client.post("/api/research-score", json=sample).json()
    feedback = stream(client, "/api/feedback/stream", sample)["result"]
    assert {card["criterion"]: card["score"] for card in feedback["criteria"]} == score["scores"]
    assert all(card["essay_quote"] in sample["essay"] and card["rubric"] for card in feedback["criteria"])
    assert len([item for card in feedback["criteria"] for item in card["subcriteria"]]) == 20

    requirements = {"prompt": sample["prompt"], "source_essay": sample["essay"],
                    "target_band": 7, "target_range": "6.5-7.5"}
    complete = stream(client, "/api/model-essay/stream", requirements)
    assert complete["type"] == "result", complete
    result = complete["result"]
    assert result["within_target_range"] is True
    assert result["commentary"]["overall_band"] == 7
    audit = client.post("/api/research-score", json={"prompt": sample["prompt"], "essay": result["essay"]}).json()
    last = result["revision_history"][-1]
    assert last["target_blind"] and audit["scores"] == last["scores"]
    assert last["essay_sha256"] == hashlib.sha256(result["essay"].encode()).hexdigest()


def test_failure_and_invalid_draft_have_distinct_http_contracts(client, sample):
    error = stream(client, "/api/feedback/stream", {**sample, "essay": FAILURE_MARKER + " " + sample["essay"]})
    assert error["type"] == "error" and "temporarily unavailable" in error["detail"]
    invalid = client.post("/api/feedback/stream", json={**sample, "essay": "  "})
    assert invalid.status_code == 422
    assert "detail" in invalid.json()
