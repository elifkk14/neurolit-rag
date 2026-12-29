"""HTTP clients tested with fake responses: no network, no API key."""

import asyncio
import json

import httpx
import pytest
import requests

import app.llm as llm
import ingest.pubmed as pubmed


class FakeResponse:
    def __init__(self, status=200, json_data=None, text="", headers=None):
        self.status_code = status
        self._json = json_data
        self.text = text
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


# ---------------------------------------------------------------- LLM clients
# httpx.MockTransport answers the client's requests in-process: no network, no API key.


def scripted(*responses, sent=None):
    """A transport that returns the given httpx.Response objects in order and records requests."""
    queue = list(responses)

    def handler(request):
        if sent is not None:
            sent.append(request)
        return queue.pop(0)

    return httpx.MockTransport(handler)


def groq_ok(content="{}", usage=None):
    body = {"choices": [{"message": {"content": content}}]}
    if usage:
        body["usage"] = usage
    return httpx.Response(200, json=body)


def run(coro):
    return asyncio.run(coro)


def test_groq_sends_json_mode_and_returns_content_and_usage():
    sent = []
    transport = scripted(
        groq_ok('{"found": false}', {"prompt_tokens": 2100, "completion_tokens": 300}), sent=sent
    )
    out = run(llm.GroqClient("key-123", transport=transport).complete_json("sys", "user"))

    assert out == llm.Completion('{"found": false}', 2100, 300)
    body = json.loads(sent[0].content)
    assert sent[0].headers["authorization"] == "Bearer key-123"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert "reasoning_effort" not in body  # provider default unless configured


def test_groq_sends_reasoning_effort_when_set():
    sent = []
    client = llm.GroqClient("k", reasoning_effort="low", transport=scripted(groq_ok(), sent=sent))
    run(client.complete_json("s", "u"))
    assert json.loads(sent[0].content)["reasoning_effort"] == "low"


def test_groq_requires_api_key():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.GroqClient("")


def test_groq_http_error_propagates():
    client = llm.GroqClient("k", transport=scripted(httpx.Response(401)))
    with pytest.raises(httpx.HTTPStatusError):
        run(client.complete_json("s", "u"))


def test_groq_invalid_json_reply_is_returned_for_answer_validation_not_raised():
    # Groq's JSON mode answers 400 when the model's reply is not valid JSON.
    rejected = httpx.Response(
        400,
        json={
            "error": {
                "code": "json_validate_failed",
                "message": "Failed to generate JSON",
                "failed_generation": "Tau PET is a poem",
            }
        },
    )
    out = run(llm.GroqClient("k", transport=scripted(rejected)).complete_json("s", "u"))
    assert out == llm.Completion("Tau PET is a poem", 0, 0)


def test_groq_other_400_errors_still_raise():
    bad = httpx.Response(400, json={"error": {"code": "model_not_found", "message": "no"}})
    with pytest.raises(httpx.HTTPStatusError):
        run(llm.GroqClient("k", transport=scripted(bad)).complete_json("s", "u"))


@pytest.fixture
def no_async_sleep(monkeypatch):
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
    return waits


def test_groq_waits_retry_after_on_short_rate_limit_then_succeeds(no_async_sleep):
    transport = scripted(
        httpx.Response(429, headers={"retry-after": "7"}),
        httpx.Response(429, headers={"retry-after": "2"}),
        groq_ok(),
    )
    assert run(llm.GroqClient("k", transport=transport).complete_json("s", "u")).text == "{}"
    assert no_async_sleep == [7.0, 2.0]


def test_groq_does_not_wait_for_a_used_up_daily_quota(no_async_sleep):
    # The daily limit answers 429 with a long Retry-After: fail at once instead of waiting 3 x 30 s.
    transport = scripted(httpx.Response(429, headers={"retry-after": "167"}))
    with pytest.raises(llm.QuotaExceeded) as exc:
        run(llm.GroqClient("k", transport=transport).complete_json("s", "u"))
    assert exc.value.retry_after_s == 167 and no_async_sleep == []


def test_groq_gives_up_after_max_retries(no_async_sleep):
    transport = scripted(*[httpx.Response(429, headers={"retry-after": "1"})] * 4)
    with pytest.raises(httpx.HTTPStatusError):
        run(llm.GroqClient("k", transport=transport).complete_json("s", "u"))
    assert len(no_async_sleep) == 3


def test_ollama_uses_json_format_and_reports_usage():
    sent = []
    reply = httpx.Response(200, json={"message": {"content": "{}"}, "prompt_eval_count": 50, "eval_count": 9})
    out = run(
        llm.OllamaClient("http://h:11434/", transport=scripted(reply, sent=sent)).complete_json("s", "u")
    )
    assert out == llm.Completion("{}", 50, 9)
    body = json.loads(sent[0].content)
    assert str(sent[0].url) == "http://h:11434/api/chat"
    assert body["format"] == "json" and body["stream"] is False


@pytest.mark.parametrize(("provider", "expected"), [("groq", llm.GroqClient), ("ollama", llm.OllamaClient)])
def test_get_llm_picks_provider_from_config(monkeypatch, provider, expected):
    monkeypatch.setattr(llm.config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(llm.config, "GROQ_API_KEY", "k")
    assert isinstance(llm.get_llm(), expected)


def test_get_llm_rejects_unknown_provider(monkeypatch):
    monkeypatch.setattr(llm.config, "LLM_PROVIDER", "nope")
    with pytest.raises(ValueError, match="nope"):
        llm.get_llm()


# ---------------------------------------------------------------- PubMed client


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(pubmed.time, "sleep", waits.append)
    return waits


class ScriptedSession:
    """Returns the prepared responses (or raises the prepared exceptions) in order."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, params))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def test_eutils_adds_ncbi_parameters(no_sleep):
    session = ScriptedSession(FakeResponse(text="ok"))
    pubmed.EutilsClient("me@example.org", "abc", session).get("efetch.fcgi", {"id": "1"})
    params = session.calls[0][1]
    assert params["tool"] == "neurolit-rag" and params["email"] == "me@example.org"
    assert params["api_key"] == "abc" and params["db"] == "pubmed"


def test_eutils_fetch_by_ids_asks_for_the_given_articles(no_sleep):
    session = ScriptedSession(FakeResponse(text="<xml/>"))
    assert pubmed.EutilsClient(None, None, session).fetch_by_ids(["11", "22"]) == "<xml/>"
    params = session.calls[0][1]
    assert params["id"] == "11,22" and params["retmode"] == "xml"


def test_eutils_retries_on_429_and_network_errors_then_succeeds(no_sleep):
    session = ScriptedSession(
        FakeResponse(status=429),
        requests.ConnectionError("dns"),
        FakeResponse(status=503),
        FakeResponse(text="ok"),
    )
    resp = pubmed.EutilsClient(None, None, session).get("esearch.fcgi", {})
    assert resp.text == "ok" and len(session.calls) == 4
    assert [w for w in no_sleep if w >= 2] == [2, 4, 8]  # exponential backoff


def test_eutils_does_not_retry_client_errors(no_sleep):
    session = ScriptedSession(FakeResponse(status=400))
    with pytest.raises(requests.HTTPError):
        pubmed.EutilsClient(None, None, session).get("esearch.fcgi", {})
    assert len(session.calls) == 1


def test_eutils_gives_up_after_max_retries(no_sleep):
    session = ScriptedSession(*[FakeResponse(status=500)] * 4)
    with pytest.raises(RuntimeError, match="after 4 attempts"):
        pubmed.EutilsClient(None, None, session).get("efetch.fcgi", {})


def test_download_takes_equal_share_per_year_and_skips_duplicates(tmp_path, monkeypatch):
    class FakeClient:
        def search(self, query):
            year = int(query.rsplit("AND ", 1)[1][:4])
            return 100, f"env{year}", "1"

        def fetch_batch(self, webenv, query_key, start, size):
            return webenv  # passed through to the fake parser below

    def fake_parse(webenv):
        year = int(webenv[3:])
        # the same article "dup" appears in both years
        return [pubmed.Article(f"{year}-a", "t", "a", year, "j"), pubmed.Article("dup", "t", "a", year, "j")]

    monkeypatch.setattr(pubmed, "parse_articles", fake_parse)
    out = tmp_path / "x.jsonl"
    n = pubmed.download(FakeClient(), "q", [2020, 2021], max_records=4, out_path=out)

    assert n == 3  # 2020-a, dup, 2021-a
    assert len(out.read_text().splitlines()) == 3
