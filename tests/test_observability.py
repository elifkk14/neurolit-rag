"""Logs and metrics: what the running service records about each question."""

import json
import logging

import app.main as main
from app.observability import JsonFormatter, fingerprint
from tests.test_answer import FakeLLM
from tests.test_api import ANSWER, client  # noqa: F401 (client is a fixture)

SECRET = "my mother Ayse has memory loss, tau PET?"


def log_lines(caplog):
    fmt = JsonFormatter()
    return [json.loads(fmt.format(r)) for r in caplog.records if r.name == "app.ask"]


def test_each_question_writes_one_json_line_without_the_question_text(client, caplog):  # noqa: F811
    main.app.state.llm = FakeLLM(ANSWER)
    with caplog.at_level(logging.INFO, logger="app.ask"):
        client.post("/ask", json={"question": SECRET})
    [line] = log_lines(caplog)
    assert line["event"] == "question" and line["outcome"] == "answered"
    assert line["prompt_tokens"] == 100 and line["attempts"] == 1
    assert line["question_id"] == fingerprint(SECRET) and line["question_chars"] == len(SECRET)
    assert "Ayse" not in json.dumps(line)  # privacy: the text itself is never logged


def test_refused_answer_is_logged_and_counted(client, caplog):  # noqa: F811
    bad = {"found": True, "answer": "Fact [999].", "citations": ["999"]}
    main.app.state.llm = FakeLLM(bad, bad)
    before = refused_count(client)
    with caplog.at_level(logging.INFO, logger="app.ask"):
        assert client.post("/ask", json={"question": "tau?"}).status_code == 502
    assert log_lines(caplog)[0]["outcome"] == "refused"
    assert refused_count(client) == before + 1


def refused_count(client):  # noqa: F811
    for line in client.get("/metrics").text.splitlines():
        if line.startswith('neurolit_questions_total{outcome="refused"}'):
            return float(line.split()[-1])
    return 0.0


def test_metrics_page_is_prometheus_text(client):  # noqa: F811
    main.app.state.llm = FakeLLM(ANSWER)
    client.post("/ask", json={"question": "tau?"})
    text = client.get("/metrics").text
    assert 'neurolit_questions_total{outcome="answered"}' in text
    assert "neurolit_answer_seconds_bucket" in text
    assert 'neurolit_llm_tokens_total{kind="prompt"}' in text
