"""Ask PubMed again which stored articles are retracted, and update documents.is_retracted.

An article can be retracted years after we downloaded it. This only changes the flag: titles,
abstracts and embeddings stay as they are, so nothing has to be embedded again.

An article PubMed does not answer for keeps its current value and is reported as missing.

Usage:
  python -m ingest.refresh_retractions
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

import psycopg

from app.config import DATABASE_URL
from ingest.load import SCHEMA
from ingest.pubmed import BATCH_SIZE, EutilsClient, parse_retraction_status

log = logging.getLogger("ingest.refresh_retractions")


@dataclass
class Result:
    checked: int = 0
    newly_retracted: list[str] = field(default_factory=list)
    cleared: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def refresh(conn: psycopg.Connection, client: EutilsClient, batch_size: int = BATCH_SIZE) -> Result:
    stored = dict(conn.execute("SELECT pmid, is_retracted FROM documents ORDER BY pmid").fetchall())
    pmids = list(stored)
    result = Result()

    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        answers = parse_retraction_status(client.fetch_by_ids(batch))

        result.missing += [p for p in batch if p not in answers]
        changed = [p for p in batch if p in answers and answers[p] != stored[p]]
        result.newly_retracted += [p for p in changed if answers[p]]
        result.cleared += [p for p in changed if not answers[p]]

        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "UPDATE documents SET is_retracted = %s WHERE pmid = %s", [(answers[p], p) for p in changed]
            )
        result.checked += len(batch)
        log.info("%d/%d articles checked", result.checked, len(pmids))
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = EutilsClient(email=os.getenv("NCBI_EMAIL"), api_key=os.getenv("NCBI_API_KEY"))

    # autocommit: every batch is saved on its own, so a crash halfway loses nothing
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(SCHEMA.read_text())  # adds is_retracted to a database created before it existed
        result = refresh(conn, client)
        total = conn.execute("SELECT count(*) FROM documents WHERE is_retracted").fetchone()[0]

    log.info("newly retracted: %s", result.newly_retracted or "none")
    log.info("flag cleared: %s", result.cleared or "none")
    if result.missing:
        log.warning("no answer for %d articles, kept as they were: %s", len(result.missing), result.missing)
    log.info("done: %d checked, %d retracted in the database", result.checked, total)


if __name__ == "__main__":
    main()
