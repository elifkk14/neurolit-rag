"""What the running service tells us about itself: one JSON log line per question, and metrics.

Logs answer "what happened to THIS question?"; metrics answer "how is the service doing
OVERALL?" (how many questions, how many refused, how slow, how many tokens).

Privacy: the question text is NOT logged. Visitors may type personal health details, and a log
is kept and read by people. We log its length and a short fingerprint instead: the same
question always gets the same fingerprint, so repeats can be spotted without storing the text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

from prometheus_client import Counter, Histogram

# ---------------------------------------------------------------- structured logs


class JsonFormatter(logging.Formatter):
    """Format every log record as one JSON object per line.

    A hosting platform's log viewer (Render) and log tools can search and filter JSON fields
    ("outcome = refused"); a free-text line can only be grepped.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))  # structured fields passed with extra={"fields": ...}
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def setup_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per HTTP call is noise


def fingerprint(question: str) -> str:
    """Short, stable id for a question (first 12 hex chars of SHA-256), instead of its text."""
    return hashlib.sha256(question.strip().lower().encode()).hexdigest()[:12]


# ---------------------------------------------------------------- metrics (Prometheus format)
# Counter: a number that only goes up (questions so far). Histogram: counts values in buckets
# (how many answers took <1 s, <2 s, ...), from which averages and percentiles are computed.

QUESTIONS = Counter(
    "neurolit_questions_total",
    "Questions answered by /ask, by outcome",
    ["outcome"],  # answered | not_found | refused | llm_unavailable | quota_exceeded
)
LATENCY = Histogram(
    "neurolit_answer_seconds",
    "Time from question to answer (retrieval + LLM)",
    buckets=(0.5, 1, 2, 3, 5, 8, 13, 21, 34, 60),
)
TOKENS = Counter("neurolit_llm_tokens_total", "Tokens used, as counted by the LLM provider", ["kind"])
RETRIES = Counter("neurolit_answer_retries_total", "Answers that passed the checks only on a retry")


def record_question(question: str, outcome: str, seconds: float, **fields) -> None:
    """Count the question in the metrics and write its log line."""
    QUESTIONS.labels(outcome).inc()
    LATENCY.observe(seconds)
    TOKENS.labels("prompt").inc(fields.get("prompt_tokens", 0))
    TOKENS.labels("completion").inc(fields.get("completion_tokens", 0))
    if fields.get("attempts", 1) > 1:
        RETRIES.inc()
    logging.getLogger("app.ask").info(
        "question %s",
        outcome,
        extra={
            "fields": {
                "event": "question",
                "outcome": outcome,
                "question_id": fingerprint(question),
                "question_chars": len(question),
                "seconds": round(seconds, 3),
                **fields,
            }
        },
    )
