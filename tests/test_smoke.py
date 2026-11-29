"""The smoke test's own logic, with a fake server (the real run happens in CI after a deploy)."""

import pytest

from scripts.smoke import check_answer, wait_for_health

GOOD = {
    "found": True,
    "sources": [{"pmid": "1"}],
    "checks": {"sentences": 2, "cited_sentences": 2, "cited_pmids_retrieved": True},
    "usage": {"prompt_tokens": 2000, "completion_tokens": 900},
}


def test_good_answer_passes():
    assert check_answer(200, GOOD).startswith("OK")


@pytest.mark.parametrize(
    ("status", "body"),
    [(200, {**GOOD, "found": False, "sources": []}), (502, {"detail": "refused"}), (500, {})],
)
def test_broken_answers_fail(status, body):
    with pytest.raises(SystemExit, match="FAIL"):
        check_answer(status, body)


def test_used_up_quota_is_a_warning_not_a_failure():
    assert check_answer(503, {"detail": "The free language model quota is used up."}).startswith("WARN")
    with pytest.raises(SystemExit):  # any other 503 is a real failure
        check_answer(503, {"detail": "database unavailable"})


def test_waits_until_the_new_version_is_live():
    replies = iter(
        [
            (503, {}),  # still deploying
            (200, {"chunks": 6007, "version": "old1234", "llm": "x"}),  # old version still serving
            (200, {"chunks": 6007, "version": "new5678", "llm": "x"}),
        ]
    )
    sleeps = []
    body = wait_for_health(
        "http://x", "new5678abc", 600, get=lambda url, timeout: next(replies), sleep=sleeps.append
    )
    assert body["version"] == "new5678" and len(sleeps) == 2


def test_gives_up_after_the_wait():
    with pytest.raises(SystemExit, match="FAIL /health"):
        wait_for_health("http://x", None, 0, get=lambda url, timeout: (503, {}), sleep=lambda s: None)
