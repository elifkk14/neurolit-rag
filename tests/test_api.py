"""API tests. No database, embedding model or LLM is used: they are replaced with fakes.

`TestClient(app)` without a `with` block does not run the startup code, so we set
`app.state` ourselves.
"""

from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.ratelimit import SlidingWindowLimiter
from app.retrieve import Passage
from tests.test_answer import FakeLLM

PASSAGES = [Passage("111", "Tau PET study", 2021, "J1", "Tau PET predicts decline.", 0.9123)]


class FakePool:
    def __init__(self, fail=False):
        self.fail = fail

    @contextmanager
    def connection(self, timeout=None):
        if self.fail:
            raise ConnectionError("db down")

        class Conn:
            def execute(self, *_):
                class Cur:
                    def fetchone(self):
                        return (6007,)

                return Cur()

        yield Conn()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "retrieve", lambda conn, q: PASSAGES)
    main.app.state.pool = FakePool()
    # limits off by default; the rate-limit tests below switch them on
    main.app.state.client_limiter = SlidingWindowLimiter(0, 60)
    main.app.state.global_limiter = SlidingWindowLimiter(0, 60)
    return TestClient(main.app)


def test_health_reports_chunk_count(client):
    main.app.state.llm = FakeLLM()
    assert client.get("/health").json() == {"status": "ok", "chunks": 6007, "llm": "fake", "version": "dev"}


def test_health_is_503_when_database_is_down(client):
    main.app.state.pool = FakePool(fail=True)
    assert client.get("/health").status_code == 503


def test_ask_returns_answer_sources_and_timings(client):
    main.app.state.llm = FakeLLM(
        {"found": True, "answer": "Tau PET predicts decline [111].", "citations": []}
    )
    body = client.post("/ask", json={"question": "  tau vs amyloid?  "}).json()
    assert body["question"] == "tau vs amyloid?"
    assert body["found"] is True
    assert body["sources"][0] == {
        "pmid": "111",
        "title": "Tau PET study",
        "journal": "J1",
        "year": 2021,
        "url": "https://pubmed.ncbi.nlm.nih.gov/111/",
        "score": 0.912,
    }
    assert set(body["timings"]) == {"retrieval_ms", "llm_ms"}


@pytest.mark.parametrize("question", ["", "ab", "x" * 501])
def test_ask_rejects_too_short_or_long_questions(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 422


def test_ask_is_502_when_model_keeps_inventing_sources(client):
    bad = {"found": True, "answer": "Fact [999].", "citations": ["999"]}
    main.app.state.llm = FakeLLM(bad, bad)
    assert client.post("/ask", json={"question": "tau?"}).status_code == 502


def test_ask_is_503_when_llm_provider_is_down(client):
    class DownLLM:
        name = "down"

        async def complete_json(self, system, user):
            raise httpx.ConnectError("no route")

    main.app.state.llm = DownLLM()
    assert client.post("/ask", json={"question": "tau?"}).status_code == 503


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "NeuroLit" in r.text


def test_text_version_is_served_for_browsers_without_webgl(client):
    assert "/simple" in client.get("/").text  # the globe page links to it
    r = client.get("/simple")
    assert r.status_code == 200 and "NeuroLit" in r.text


def test_globe_map_is_served_compressed(client):
    r = client.get("/static/globe.json", headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers["content-encoding"] == "gzip"
    docs = r.json()["docs"]
    assert len(docs) == 5000 and {"pmid", "p", "year", "title"} <= set(docs[0])


def test_ask_returns_what_the_model_read_without_the_title_line(client, monkeypatch):
    main.app.state.llm = FakeLLM(ANSWER)
    passages = [Passage("111", "Tau PET study", 2021, "J1", "Tau PET study\nTau PET predicts decline.", 0.9)]
    monkeypatch.setattr(main, "retrieve", lambda conn, q: passages)
    body = client.post("/ask", json={"question": "tau vs amyloid?"}).json()
    assert body["retrieved"] == [
        {
            "pmid": "111",
            "title": "Tau PET study",
            "journal": "J1",
            "year": 2021,
            "url": "https://pubmed.ncbi.nlm.nih.gov/111/",
            "score": 0.9,
            "text": "Tau PET predicts decline.",
        }
    ]


ANSWER = {"found": True, "answer": "Tau PET predicts decline [111].", "citations": []}


def test_ask_is_429_after_per_client_limit(client):
    main.app.state.llm = FakeLLM(*[ANSWER] * 3)
    main.app.state.client_limiter = SlidingWindowLimiter(2, 600)
    codes = [client.post("/ask", json={"question": "tau?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_global_limit_rejection_does_not_use_up_the_client_quota(client):
    main.app.state.llm = FakeLLM(*[ANSWER] * 2)
    main.app.state.client_limiter = SlidingWindowLimiter(1, 600)
    main.app.state.global_limiter = SlidingWindowLimiter(1, 60)
    main.app.state.global_limiter.retry_after("all")  # someone else used the global quota
    resp = client.post("/ask", json={"question": "tau?"})
    assert resp.status_code == 429 and "busy" in resp.json()["detail"]
    assert int(resp.headers["retry-after"]) >= 1
    main.app.state.global_limiter = SlidingWindowLimiter(0, 60)
    assert client.post("/ask", json={"question": "tau?"}).status_code == 200


def test_client_id_uses_forwarded_header_only_when_trusted(client, monkeypatch):
    main.app.state.llm = FakeLLM(*[ANSWER] * 3)
    main.app.state.client_limiter = SlidingWindowLimiter(1, 600)
    monkeypatch.setattr(main.config, "TRUST_PROXY", True)
    for ip in ("1.1.1.1", "2.2.2.2"):  # two visitors behind the same proxy
        r = client.post("/ask", json={"question": "tau?"}, headers={"X-Forwarded-For": f"{ip}, 10.0.0.1"})
        assert r.status_code == 200
    r = client.post("/ask", json={"question": "tau?"}, headers={"X-Forwarded-For": "1.1.1.1"})
    assert r.status_code == 429


def test_ask_reports_token_usage(client):
    main.app.state.llm = FakeLLM(ANSWER)
    usage = client.post("/ask", json={"question": "tau?"}).json()["usage"]
    assert usage == {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "abstracts_used": 1,
        "abstracts_dropped": 0,
    }


def test_ask_is_503_with_retry_after_when_daily_quota_is_used_up(client):
    from app.llm import QuotaExceeded

    class NoQuotaLLM:
        name = "no-quota"

        async def complete_json(self, system, user):
            raise QuotaExceeded(167)

    main.app.state.llm = NoQuotaLLM()
    resp = client.post("/ask", json={"question": "tau?"})
    assert resp.status_code == 503 and "quota" in resp.json()["detail"]
    assert resp.headers["retry-after"] == "168"


def test_questions_waiting_for_the_llm_do_not_block_each_other(client):
    """100 questions at once, each waiting 0.5 s for a (fake) LLM, finish in about 0.5 s.

    The old design (plain `def`, one worker thread per request) is capped by the 40-thread pool:
    100 requests take 3 rounds, about 1.5 s, so this test would fail on it."""
    import asyncio
    import time

    from app.llm import Completion

    class SlowLLM:
        name = "slow"

        async def complete_json(self, system, user):
            await asyncio.sleep(0.5)
            return Completion('{"found": true, "answer": "Tau PET predicts decline [111].", "citations": []}')

    main.app.state.llm = SlowLLM()

    async def burst():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            return await asyncio.gather(*[http.post("/ask", json={"question": "tau?"}) for _ in range(100)])

    t = time.perf_counter()
    responses = asyncio.run(burst())
    elapsed = time.perf_counter() - t
    assert all(r.status_code == 200 for r in responses)
    assert elapsed < 1.2, elapsed


def test_ask_reports_the_checks_the_answer_passed(client):
    main.app.state.llm = FakeLLM(
        {
            "found": True,
            "answer": "Tau PET predicts decline [111]. It is a strong signal [111].",
            "citations": [],
        }
    )
    checks = client.post("/ask", json={"question": "tau?"}).json()["checks"]
    assert checks == {
        "sentences": 2,
        "cited_sentences": 2,
        "cited_pmids_retrieved": True,
        "attempt": 1,
        "max_attempts": 2,
    }
