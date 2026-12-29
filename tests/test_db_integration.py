"""Integration tests against a real PostgreSQL + pgvector (a separate `neurolit_test` database).

They check what unit tests with fakes cannot: the SQL itself (HNSW query, DISTINCT ON,
upsert, cascade). Embeddings are replaced with hand-made vectors so results are exact.

Run with the compose database up:  docker compose up -d db && pytest -m integration
Skipped automatically when no database is reachable.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

import app.retrieve as retrieve_mod
import ingest.load as load_mod
import ingest.refresh_retractions as refresh_mod
from app.config import EMBED_DIM

pytestmark = pytest.mark.integration

ADMIN_URL = os.getenv("TEST_ADMIN_URL", "postgresql://neurolit:neurolit@localhost:5433/neurolit")
TEST_DB = "neurolit_test"
TEST_URL = ADMIN_URL.rsplit("/", 1)[0] + f"/{TEST_DB}"
SCHEMA = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


def unit(*idx_weight: tuple[int, float]) -> np.ndarray:
    """A normalized 384-d vector with weight on chosen dimensions: easy to reason about cosine."""
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    for i, w in idx_weight:
        v[i] = w
    return v / np.linalg.norm(v)


@pytest.fixture(scope="module")
def conn():
    try:
        admin = psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("no PostgreSQL on " + ADMIN_URL)
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    c = psycopg.connect(TEST_URL)
    c.execute(SCHEMA.read_text())
    c.commit()
    register_vector(c)
    yield c
    c.close()


@pytest.fixture(autouse=True)
def clean(conn):
    conn.execute("TRUNCATE documents CASCADE")
    conn.commit()


def fake_embed(mapping: dict[str, np.ndarray]):
    """embed_passages replacement: the vector is chosen by a keyword in the chunk text."""

    def embed(texts):
        return np.stack([next(v for k, v in mapping.items() if k in t) for t in texts])

    return embed


def doc(pmid, title, abstract, year=2020):
    return {"pmid": pmid, "title": title, "abstract": abstract, "year": year, "journal": "J"}


def counts(conn):
    return conn.execute("SELECT (SELECT count(*) FROM documents), (SELECT count(*) FROM chunks)").fetchone()


def test_load_is_idempotent(conn, monkeypatch):
    monkeypatch.setattr(
        load_mod, "embed_passages", fake_embed({"tau": unit((0, 1)), "amyloid": unit((1, 1))})
    )
    docs = [doc("1", "tau", "Tau short."), doc("2", "amyloid", "Amyloid short.")]

    load_mod.load(conn, docs)
    load_mod.load(conn, docs)  # second run must not duplicate anything

    assert counts(conn) == (2, 2)


def test_reload_replaces_chunks_of_changed_document(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"tau": unit((0, 1))}))
    load_mod.load(conn, [doc("1", "tau", "Old abstract.")])
    load_mod.load(conn, [doc("1", "tau", "New abstract.")])

    texts = [r[0] for r in conn.execute("SELECT text FROM chunks WHERE pmid = '1'")]
    assert texts == ["tau\nNew abstract."]


def test_deleting_a_document_cascades_to_its_chunks(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"tau": unit((0, 1))}))
    load_mod.load(conn, [doc("1", "tau", "A.")])
    conn.execute("DELETE FROM documents WHERE pmid = '1'")
    assert counts(conn) == (0, 0)


def test_retrieve_orders_by_similarity_and_keeps_one_chunk_per_article(conn, monkeypatch):
    # Article "1" is long -> 2 chunks, both very close to the query. It must appear only once.
    long_abstract = " ".join(f"Tau sentence number {i} is here." for i in range(80))
    vectors = {
        "number 0 ": unit((0, 1.0)),  # chunk 1 of article 1: identical to the query
        "number 5": unit((0, 1.0), (2, 0.05)),  # chunk 2 of article 1: almost identical
        "amyloid": unit((0, 1.0), (1, 0.5)),  # article 2: close
        "hippocampus": unit((0, 0.2), (1, 1.0)),  # article 3: far
    }

    def embed(texts):
        out = []
        for t in texts:
            key = "number 0 " if "number 0 " in t else next(k for k in vectors if k in t and k != "number 0 ")
            out.append(vectors[key])
        return np.stack(out)

    monkeypatch.setattr(load_mod, "embed_passages", embed)
    load_mod.load(
        conn,
        [
            doc("1", "Tau", long_abstract),
            doc("2", "Amyloid", "amyloid only."),
            doc("3", "Hippo", "hippocampus only."),
        ],
    )
    assert conn.execute("SELECT count(*) FROM chunks WHERE pmid = '1'").fetchone()[0] >= 2

    monkeypatch.setattr(retrieve_mod, "embed_query", lambda q: unit((0, 1.0)))
    results = retrieve_mod.retrieve(conn, "tau?", k=3, mode="vector")

    assert [p.pmid for p in results] == ["1", "2", "3"]  # each article once, best first
    assert results[0].score == pytest.approx(1.0, abs=1e-4)
    assert results[0].score > results[1].score > results[2].score
    assert retrieve_mod.retrieve(conn, "tau?", k=2, mode="vector")[-1].pmid == "2"  # k is respected


def test_vector_query_uses_hnsw_index(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"x": unit((0, 1))}))
    load_mod.load(conn, [doc(str(i), "x", "x.") for i in range(50)])
    conn.execute("ANALYZE chunks")
    conn.execute("SET enable_seqscan = off")  # tiny table: force the planner to show its index choice
    plan = "\n".join(
        r[0]
        for r in conn.execute(
            "EXPLAIN SELECT pmid FROM chunks ORDER BY embedding <=> %s LIMIT 5", (unit((0, 1)),)
        )
    )
    conn.execute("RESET enable_seqscan")
    assert "chunks_embedding_hnsw" in plan


def test_keyword_mode_matches_stemmed_words(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"": unit((0, 1))}))
    load_mod.load(
        conn,
        [
            doc("1", "Perfusion", "Arterial spin labeling measured cerebral perfusion in carriers."),
            doc("2", "Glucose", "FDG measured glucose metabolism."),
            doc("3", "Unrelated", "Nothing relevant here."),
        ],
    )
    load_mod.refresh_term_stats(conn)
    # "labelled" and "carrier" must match "labeling" and "carriers" through English stemming
    results = retrieve_mod.retrieve(
        conn, "arterial spin labelled perfusion in mutation carrier", k=5, mode="keyword"
    )
    assert [p.pmid for p in results] == ["1"]


def test_hybrid_mode_returns_articles_found_by_either_method(conn, monkeypatch):
    vectors = {"meaning": unit((0, 1.0)), "words": unit((1, 1.0))}
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed(vectors))
    load_mod.load(
        conn,
        [doc("1", "A", "meaning only text."), doc("2", "B", "words hippocampus atrophy.")],
    )
    load_mod.refresh_term_stats(conn)
    monkeypatch.setattr(retrieve_mod, "embed_query", lambda q: unit((0, 1.0)))  # close to article 1
    results = retrieve_mod.retrieve(conn, "hippocampus atrophy", k=5, mode="hybrid")  # words match article 2
    assert {p.pmid for p in results} == {"1", "2"}


def test_keyword_search_ignores_words_found_in_most_chunks(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"": unit((0, 1))}))
    # "alzheimer" is in every chunk -> carries no information; "streptozotocin" is rare
    docs = [doc(str(i), f"T{i}", f"Alzheimer cohort number {i}.") for i in range(30)]
    docs.append(doc("rat", "Rat", "Alzheimer streptozotocin rat model."))
    load_mod.load(conn, docs)
    load_mod.refresh_term_stats(conn)

    ranked = [p.pmid for p in retrieve_mod.retrieve(conn, "alzheimer streptozotocin", k=5, mode="keyword")]
    assert ranked == ["rat"]  # "alzheimer" (in every chunk) is dropped, so only the rare word counts


def test_keyword_search_weights_rare_words_higher(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"": unit((0, 1))}))
    docs = [doc(f"m{i}", f"M{i}", f"Transgenic mice study {i}.") for i in range(5)]
    docs += [doc(f"x{i}", f"X{i}", f"Human cohort {i}.") for i in range(10)]
    docs.append(doc("gd", "Gd", "Gadolinium contrast in humans."))
    load_mod.load(conn, docs)
    load_mod.refresh_term_stats(conn)

    ranked = [
        p.pmid
        for p in retrieve_mod.retrieve(conn, "gadolinium probes in transgenic mice", k=3, mode="keyword")
    ]
    # "gadolinium" (1 chunk) outweighs "transgenic" + "mice" (5 chunks each) on its own
    assert ranked[0] == "gd"


def test_retraction_status_is_stored(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"tau": unit((0, 1))}))

    article = doc("1", "tau", "Some abstract.")
    article["is_retracted"] = True

    load_mod.load(conn, [article])

    row = conn.execute("SELECT is_retracted FROM documents WHERE pmid = '1'").fetchone()
    assert row[0] is True


def test_reload_updates_retraction_status(conn, monkeypatch):
    # A paper can be retracted after we first downloaded it.
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"tau": unit((0, 1))}))
    article = doc("1", "tau", "Some abstract.")

    load_mod.load(conn, [{**article, "is_retracted": False}])
    load_mod.load(conn, [{**article, "is_retracted": True}])

    row = conn.execute("SELECT is_retracted FROM documents WHERE pmid = '1'").fetchone()
    assert row[0] is True


def test_old_download_without_status_keeps_the_known_status(conn, monkeypatch):
    # Files downloaded before is_retracted existed say nothing about it, so they must not clear a warning.
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"tau": unit((0, 1))}))
    article = doc("1", "tau", "Some abstract.")

    load_mod.load(conn, [{**article, "is_retracted": True}])
    load_mod.load(conn, [article])

    row = conn.execute("SELECT is_retracted FROM documents WHERE pmid = '1'").fetchone()
    assert row[0] is True


class FakePubMed:
    """Answers with the given statuses; an article that is not listed gets no answer."""

    def __init__(self, status: dict[str, bool]):
        self.status = status
        self.batches = []

    def fetch_by_ids(self, pmids):
        self.batches.append(pmids)
        records = "".join(
            f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><PublicationTypeList>
              <PublicationType UI="{"D016441" if self.status[pmid] else "D016428"}"/>
            </PublicationTypeList></Article></MedlineCitation></PubmedArticle>"""
            for pmid in pmids
            if pmid in self.status
        )
        return f"<PubmedArticleSet>{records}</PubmedArticleSet>"


def test_refresh_updates_only_the_retraction_status(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"": unit((0, 1))}))
    docs = [doc("1", "A", "a."), doc("2", "B", "b."), {**doc("3", "C", "c."), "is_retracted": True}]
    load_mod.load(conn, docs)
    content = (
        "SELECT d.pmid, title, abstract, c.id, c.text FROM documents d JOIN chunks c USING (pmid) ORDER BY 1"
    )
    before = conn.execute(content).fetchall()

    pubmed = FakePubMed({"1": True, "2": False})  # no answer for article 3
    result = refresh_mod.refresh(conn, pubmed, batch_size=2)

    status = dict(conn.execute("SELECT pmid, is_retracted FROM documents").fetchall())
    assert status == {"1": True, "2": False, "3": True}  # no answer is not "fine": 3 keeps its warning
    assert result.checked == 3 and result.missing == ["3"]
    assert result.newly_retracted == ["1"] and result.cleared == []
    assert pubmed.batches == [["1", "2"], ["3"]]
    assert conn.execute(content).fetchall() == before


def test_refresh_clears_a_flag_that_pubmed_no_longer_has(conn, monkeypatch):
    monkeypatch.setattr(load_mod, "embed_passages", fake_embed({"": unit((0, 1))}))
    load_mod.load(conn, [{**doc("1", "A", "a."), "is_retracted": True}])

    result = refresh_mod.refresh(conn, FakePubMed({"1": False}))

    assert conn.execute("SELECT is_retracted FROM documents").fetchone()[0] is False
    assert result.cleared == ["1"]
