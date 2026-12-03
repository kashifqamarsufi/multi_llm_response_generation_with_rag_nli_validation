import asyncio
import json

from models import ollama_client


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def test_generate_uses_http_fallback_when_python_client_is_unavailable(monkeypatch):
    monkeypatch.setattr(ollama_client, "OLLAMA_AVAILABLE", False)
    monkeypatch.setattr(ollama_client, "AsyncClient", None)

    def fake_urlopen(req, timeout=30):
        return FakeResponse({"response": "hello from fallback"})

    monkeypatch.setattr(ollama_client.urllib.request, "urlopen", fake_urlopen)

    client = ollama_client.OllamaClient()
    result = asyncio.run(client.generate("tinyllama", "Say hi"))

    assert result == "hello from fallback"


def test_http_failure_cannot_become_a_candidate(monkeypatch):
    import pytest
    monkeypatch.setattr(ollama_client, "OLLAMA_AVAILABLE", False)
    monkeypatch.setattr(ollama_client.urllib.request, "urlopen", lambda *a, **kw: FakeResponse({"response": " "}))
    with pytest.raises(RuntimeError, match="Empty Ollama response"):
        asyncio.run(ollama_client.OllamaClient().generate("tinyllama", "Q"))
