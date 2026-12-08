from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_core_api_endpoints_smoke():
    assert client.get('/health').status_code == 200
    assert client.get('/').status_code == 200

    churn = client.post('/predict/churn', json={
        'age': 35, 'city': 'Chennai', 'tenure_months': 24,
        'monthly_spend': 2400, 'support_calls': 1,
    })
    assert churn.status_code == 200
    assert 'prediction' in churn.json()

    ticket = client.post('/predict/ticket', json={'text': 'My delivery is delayed and urgent'})
    assert ticket.status_code == 200
    assert {'category', 'priority', 'intent'} <= ticket.json().keys()

    document = client.post('/analyze/document', json={
        'text': 'Candidate: Jane. Experience: 4 years. Skills: Python and SQL.'
    })
    assert document.status_code == 200
    assert 'skills' in document.json()

    search = client.post('/search', json={'query': 'refund policy'})
    assert search.status_code == 200 and search.json()['results']

    ask = client.post('/ask', json={'query': 'refund policy'})
    assert ask.status_code == 200 and 'answer' in ask.json()

    chat = client.post('/chat', json={'query': 'refund policy'})
    assert chat.status_code == 200 and 'sources' in chat.json()

    stream = client.post('/chat/stream', json={'query': 'refund policy'})
    assert stream.status_code == 200 and stream.text.strip()

    usage = client.get('/usage')
    assert usage.status_code == 200


def test_agent_approval_api_smoke():
    created = client.post('/agent/run', json={
        'action': 'draft_email',
        'arguments': {'to': 'demo@example.com', 'subject': 'Test', 'body': 'Draft only'},
    })
    assert created.status_code == 200
    action_id = created.json()['result']['action_id']

    pending = client.get('/pending-actions')
    assert pending.status_code == 200
    assert any(item['id'] == action_id for item in pending.json()['pending_actions'])

    rejected = client.post(f'/pending-actions/{action_id}/reject')
    assert rejected.status_code == 200
    assert rejected.json()['status'] == 'rejected'


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setenv('API_KEY', 'test-secret-key')
    assert client.post('/search', json={'query': 'refund policy'}).status_code == 401
    allowed = client.post(
        '/search',
        json={'query': 'refund policy'},
        headers={'x-api-key': 'test-secret-key'},
    )
    assert allowed.status_code == 200
    monkeypatch.delenv('API_KEY', raising=False)
