"""Verify the web gateway keeps upstream status, request IDs, and stream events."""

import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from services.api import main as api
from services.web import main as web
from tests.support.product import install
from tests.support.rubric import ESSAY


def test_gateway_proxies_readiness_and_stream(monkeypatch):
    install(monkeypatch)
    upstream = httpx.ASGITransport(app=api.app)
    monkeypatch.setattr(web, "httpx", SimpleNamespace(
        AsyncClient=lambda **options: httpx.AsyncClient(transport=upstream, **options),
        HTTPError=httpx.HTTPError,
    ))
    with TestClient(web.app) as client:
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json()["scorer"]["scorer_format"] == "modernbert-moe-v1"
        assert ready.headers["x-request-id"]

        payload = {"prompt": "Should cities fund public transport?", "essay": ESSAY}
        with client.stream("POST", "/api/feedback/stream", json=payload) as stream:
            assert stream.headers["x-request-id"]
            assert "application/x-ndjson" in stream.headers["content-type"]
            assert stream.headers["x-accel-buffering"] == "no"
            events = [json.loads(line) for line in stream.iter_lines()]
        assert events[0]["phase"] == "accepted"
        assert events[-1]["type"] == "result"

        invalid = client.post("/api/feedback/stream", json={**payload, "essay": ""})
        assert invalid.status_code == 422
        assert invalid.json()["detail"][0]["loc"] == ["body", "essay"]


def test_gateway_reports_unreachable_api(monkeypatch):
    def offline(request):
        raise httpx.ConnectError("Unavailable in test", request=request)

    transport = httpx.MockTransport(offline)
    monkeypatch.setattr(web, "httpx", SimpleNamespace(
        AsyncClient=lambda **options: httpx.AsyncClient(transport=transport, **options),
        HTTPError=httpx.HTTPError,
    ))
    with TestClient(web.app) as client:
        response = client.get("/api/ready")
        assert response.status_code == 503
        assert "API is unavailable" in response.json()["detail"]
