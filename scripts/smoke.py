"""Smoke test: after a deploy, is the live service up, on the new version, and answering?

A smoke test is not a full test suite: it is the quick "does it turn on without smoke" check
on the real deployment, with the real database and LLM. CI runs it after every deploy.

  python scripts/smoke.py https://neurolit-2e56.onrender.com
  python scripts/smoke.py https://neurolit-2e56.onrender.com --expect-version 1a2b3c4 --wait 600

Standard library only, so CI can run it without installing anything.
Exit code 0 = pass, 1 = fail.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

QUESTION = "Can FDG-PET distinguish Alzheimer's disease from frontotemporal dementia?"


def request(url: str, body: dict | None = None, timeout: float = 90) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except json.JSONDecodeError:
            return exc.code, {}


def wait_for_health(
    base: str, expect_version: str | None, wait_s: float, get=request, sleep=time.sleep
) -> dict:
    """Poll /health until it is OK (and on the expected version), or give up after wait_s.

    The free server may be asleep (about a minute to wake) or still deploying (a few minutes),
    so a single request is not enough."""
    deadline = time.monotonic() + wait_s
    last = "no response"
    while True:
        try:
            status, body = get(f"{base}/health", timeout=90)
            if status == 200 and body.get("chunks", 0) > 0:
                if not expect_version or body.get("version") == expect_version[:7]:
                    return body
                last = f"still on version {body.get('version')}, waiting for {expect_version[:7]}"
            else:
                last = f"HTTP {status}: {body}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if time.monotonic() >= deadline:
            raise SystemExit(f"FAIL /health: {last}")
        print(f"  waiting: {last}")
        sleep(15)


def check_answer(status: int, body: dict) -> str:
    """Judge the /ask response. Returns a message on success, raises SystemExit on failure."""
    quota_used_up = status == 503 and "quota" in str(body.get("detail", "")).lower()
    if status == 429 or quota_used_up:
        # The service works; the free LLM quota or the demo's rate limit is just used up right now.
        return f"WARN /ask: HTTP {status} ({body.get('detail')}); service is up, LLM quota is not"
    if status != 200:
        raise SystemExit(f"FAIL /ask: HTTP {status}: {body}")
    checks = body.get("checks", {})
    if not body.get("found") or not body.get("sources"):
        raise SystemExit(
            f"FAIL /ask: no cited answer for a question the corpus answers: {body.get('answer')!r}"
        )
    if checks.get("cited_sentences") != checks.get("sentences") or not checks.get("cited_pmids_retrieved"):
        raise SystemExit(f"FAIL /ask: answer did not pass its checks: {checks}")
    tokens = body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]
    return f"OK   /ask: {len(body['sources'])} sources, {checks['sentences']} sentences, {tokens} tokens"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url", help="base URL of the deployment")
    parser.add_argument("--expect-version", help="git commit the new deploy must report in /health")
    parser.add_argument("--wait", type=float, default=180, help="seconds to wait for /health (default 180)")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    health = wait_for_health(base, args.expect_version, args.wait)
    print(f"OK   /health: version {health.get('version')}, {health['chunks']} chunks, {health['llm']}")
    t = time.perf_counter()
    status, body = request(f"{base}/ask", {"question": QUESTION})
    print(check_answer(status, body) + f" ({time.perf_counter() - t:.1f} s)")


if __name__ == "__main__":
    sys.exit(main())
