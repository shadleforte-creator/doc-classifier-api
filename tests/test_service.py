from fastapi.testclient import TestClient

import logstore
from conftest import DOCS
from service import create_app


def make_client(model, tmp_path, key=None):
    return TestClient(create_app(model=model, db=tmp_path / "t.db", api_key=key))


def test_health_lists_classes(model, tmp_path):
    with make_client(model, tmp_path) as client:
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "NDA" in body["classes"]


def test_classify_returns_fields_and_logs_the_request(model, tmp_path):
    with make_client(model, tmp_path) as client:
        reply = client.post("/classify", json={"text": DOCS["Invoice"]})
        assert reply.status_code == 200
        body = reply.json()
        assert body["label"] == "Invoice"
        assert 0 < body["confidence"] <= 1
        assert set(body) >= {"parties", "dates", "amounts", "latency_ms", "probabilities"}
        assert client.get("/stats").json()["requests"] == 1
    assert len(logstore.load(tmp_path / "t.db")) == 1


def test_document_text_is_never_stored(model, tmp_path):
    with make_client(model, tmp_path) as client:
        client.post("/classify", json={"text": DOCS["NDA"]})
    assert "text" not in logstore.load(tmp_path / "t.db").columns


def test_short_or_blank_text_is_rejected(model, tmp_path):
    with make_client(model, tmp_path) as client:
        assert client.post("/classify", json={"text": "too short"}).status_code == 422
        assert client.post("/classify", json={"text": " " * 40}).status_code == 422
        assert client.get("/stats").json()["requests"] == 0


def test_api_key_is_required_when_set(model, tmp_path):
    with make_client(model, tmp_path, key="secret") as client:
        body = {"text": DOCS["Contract"]}
        assert client.post("/classify", json=body).status_code == 401
        assert client.post("/classify", json=body, headers={"x-api-key": "wrong"}).status_code == 401
        assert client.post("/classify", json=body, headers={"x-api-key": "secret"}).status_code == 200
        assert client.get("/health").status_code == 200
