"""eval.run must survive a dropped connection instead of losing the whole run."""

import httpx

import eval.run as run


def test_answer_with_quota_wait_retries_once_after_a_dropped_connection(monkeypatch):
    calls = []

    async def flaky(question, passages, llm):
        calls.append(question)
        if len(calls) == 1:
            raise httpx.ConnectError("connection dropped")
        return "answer"

    monkeypatch.setattr("app.answer.answer_question", flaky)
    monkeypatch.setattr(run.time, "sleep", lambda s: None)
    assert run.answer_with_quota_wait("q", [], llm=None) == "answer"
    assert len(calls) == 2
