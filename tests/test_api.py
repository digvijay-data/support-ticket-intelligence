from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_analyze_endpoint():
    r = client.post("/v1/tickets/analyze", json={"description": "Order not delivered yet, tracking stuck"})
    assert r.status_code == 200
    assert r.json()["category"] == "Shipping & Delivery"


def test_batch_endpoint():
    r = client.post("/v1/tickets/batch", json={"tickets": [{"description": "charged twice"},
                                                          {"description": "add dark mode please"}]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_validation_error():
    assert client.post("/v1/tickets/analyze", json={"description": ""}).status_code == 422


def test_intents_endpoint():
    r = client.post("/v1/intents", json={"messages": ["Why was I charged twice for the same payment?"]})
    assert r.status_code == 200
    assert r.json()[0]["intent"] == "transaction_charged_twice"
    assert r.json()[0]["needs_human"] is False
