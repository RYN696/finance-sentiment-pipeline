import json

import httpx
import pytest
from openai import OpenAI

from finsent import llm


def fake_client(handler, base_url="http://fake/v1", max_retries=0):
    """A real OpenAI client whose HTTP requests go to `handler` instead of the network."""
    return OpenAI(api_key="test", base_url=base_url, max_retries=max_retries,
                  http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def chat_response(content):
    return httpx.Response(200, json={
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
    })


@pytest.fixture
def requests_sent(monkeypatch):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return chat_response("Sentiment: positive")

    monkeypatch.setattr(llm, "get_client", lambda provider: fake_client(handler))
    return sent


def test_generate_sends_prompt_with_temperature_and_seed_to_ollama(requests_sent):
    answer = llm.generate("Classify this.", model="mistral", provider="ollama")

    assert answer == "Sentiment: positive"
    assert requests_sent == [{
        "model": "mistral",
        "messages": [{"role": "user", "content": "Classify this."}],
        "temperature": 0,
        "seed": 42,
    }]


@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_hosted_providers_get_no_seed(requests_sent, provider):
    llm.generate("Classify this.", model="some-model", provider=provider)
    assert "seed" not in requests_sent[0]
    assert requests_sent[0]["temperature"] == 0


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    statuses = iter([429, 200])

    def handler(request):
        if next(statuses) == 429:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message": "slow down"}})
        return chat_response("ok")

    monkeypatch.setattr(llm, "get_client", lambda provider: fake_client(handler, max_retries=1))
    assert llm.generate("p", model="m", provider="groq") == "ok"


@pytest.mark.parametrize("status, expected", [
    (429, "continue the run with --resume"),
    (401, "Check GROQ_API_KEY"),
    (404, "model 'm' was not found"),
])
def test_errors_become_clear_messages(monkeypatch, status, expected):
    handler = lambda request: httpx.Response(status, json={"error": {"message": "error"}})
    monkeypatch.setattr(llm, "get_client", lambda provider: fake_client(handler))

    with pytest.raises(llm.LLMError, match=expected):
        llm.generate("p", model="m", provider="groq")


def test_missing_ollama_model_suggests_ollama_pull(monkeypatch):
    handler = lambda request: httpx.Response(404, json={"error": {"message": "not found"}})
    monkeypatch.setattr(llm, "get_client", lambda provider: fake_client(handler))

    with pytest.raises(llm.LLMError, match="ollama pull mistral"):
        llm.generate("p", model="mistral", provider="ollama")


def test_unreachable_server(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(llm, "get_client", lambda provider: fake_client(handler))

    with pytest.raises(llm.LLMError, match="Is Ollama running"):
        llm.generate("p", model="m", provider="ollama")


def test_get_client_uses_the_provider_url_and_key(monkeypatch):
    llm.get_client.cache_clear()
    monkeypatch.setenv("GROQ_API_KEY", "secret")

    client = llm.get_client("groq")

    assert str(client.base_url).startswith("https://api.groq.com/openai/v1")
    assert client.api_key == "secret"
    llm.get_client.cache_clear()


def test_get_client_without_api_key(monkeypatch):
    llm.get_client.cache_clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY is not set"):
        llm.get_client("gemini")


def test_unknown_provider():
    with pytest.raises(llm.LLMError, match="Unknown LLM provider 'openrouter'"):
        llm.get_client("openrouter")


def test_json_schema_is_enforced_where_supported(requests_sent):
    schema = {"type": "object", "properties": {}}
    llm.generate("p", model="m", provider="ollama", json_schema=schema)
    llm.generate("p", model="m", provider="groq", json_schema=schema)

    assert requests_sent[0]["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "response", "schema": schema}}
    assert requests_sent[1]["response_format"] == {"type": "json_object"}


def test_no_response_format_without_schema(requests_sent):
    llm.generate("p", model="m", provider="ollama")
    assert "response_format" not in requests_sent[0]
