"""Public-source retrieval regressions. No network access or personal database required."""

import json
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from eduecon_radar.db import Database
from eduecon_radar.schemas import PaperMetadata
from eduecon_radar.services.crossref import CrossrefClient
from eduecon_radar.services.journal_sync import JournalSyncService
from eduecon_radar.services.local_pipeline import ensure_paper_statuses
from eduecon_radar.services.metadata_provenance import load_source_priorities
from eduecon_radar.services.migration_integrity import migrate_database
from eduecon_radar.services.paper_lifecycle import (
    paper_is_tombstoned,
    preview_paper_removal,
    remove_paper,
    restore_paper_tombstone,
)
from eduecon_radar.services.profile_registry import load_profile_registry
from eduecon_radar.services.profile_store import profile_paper_ids, record_human_reviews

PROFILE = "labor_economics"
START = date(2025, 1, 1)


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "library.db")
    migrate_database(db.path, "production", dry_run=False)
    journal = load_profile_registry().profile(PROFILE).registry().by_key("labour_economics")
    return db, journal, db.upsert_journal(journal.as_journal_config())


def _paper(key, year=2025, abstract=None):
    doi = f"10.1000/{key}"
    return PaperMetadata(
        doi=doi, title="Editorial", authors=[], issue_date=date(year, 1, 1),
        source_metadata={"DOI": doi}, source_url=f"https://doi.org/{doi}", abstract=abstract,
    )


def _sync(db, journal, items):
    client = SimpleNamespace(fetch=lambda *args, **kwargs: items)
    service = JournalSyncService(db, client, profile_id=PROFILE)
    result, = service.sync(
        (journal,), since=START, until=date(2026, 12, 31), per_journal_limit=None
    )
    assert not result.query_errors
    return service.last_run_id, result


@pytest.mark.parametrize("year", [2025, 2026])
def test_distinct_dois_cannot_share_metadata_reviews_or_removal(library, year):
    db, journal, jid = library
    first = _paper("first")
    second = _paper("second", year, "Only the second item supplied this abstract.")
    first_id, _ = db.upsert_paper(first, jid)
    record_human_reviews(db, profile_id=PROFILE, drafts={first_id: ("related", "keep")})
    _, result = _sync(db, journal, [first, second])
    assert result.inserted == 1
    assert len(result.matched_paper_ids) == 2
    with db.connect() as c:
        rows = c.execute("SELECT * FROM papers ORDER BY id").fetchall()
        assert [r["doi"] for r in rows] == [first.doi, second.doi]
        assert [r["abstract"] for r in rows] == [None, second.abstract]
        assert [r["source_url"] for r in rows] == [first.source_url, second.source_url]
        source = json.loads(rows[1]["source_metadata_json"])["abstract_provenance"]
        assert source["matched_doi"] == second.doi
        assert c.execute("SELECT paper_id FROM paper_profile_reviews").fetchone()[0] == first_id
    _, again = _sync(db, journal, [second, first])
    assert again.unchanged == 2
    if year == START.year:
        with pytest.raises(ValueError, match="无法唯一识别"):
            db.upsert_paper(PaperMetadata(title=first.title, issue_date=START), jid)
    assert preview_paper_removal(db, first_id).has_human_data
    remove_paper(db, first_id)
    assert paper_is_tombstoned(db, first, jid)
    assert not paper_is_tombstoned(db, second, jid)
    _, after = _sync(db, journal, [first, second])
    assert after.ignored == 1
    assert after.matched_paper_ids == [rows[1]["id"]]
    remove_paper(db, rows[1]["id"])
    assert paper_is_tombstoned(db, second, jid)


def test_removal_never_recycles_historical_ids_even_after_re_admission(library):
    db, journal, jid = library
    old = _paper("old")
    run_id, result = _sync(db, journal, [old])
    old_id, = result.matched_paper_ids
    ensure_paper_statuses(db, run_id)
    remove_paper(db, old_id)
    replacement_id, inserted = db.upsert_paper(_paper("new"), jid)
    assert inserted and replacement_id > old_id
    assert ensure_paper_statuses(db, run_id) == ()
    assert replacement_id not in profile_paper_ids(db, PROFILE)
    assert restore_paper_tombstone(db, doi=old.doi)
    _, admitted = _sync(db, journal, [old])
    admitted_id, = admitted.matched_paper_ids
    assert admitted_id > replacement_id
    remove_paper(db, admitted_id)
    assert paper_is_tombstoned(db, old, jid)
    with db.connect() as c:
        removed = c.execute("SELECT json_extract(archived_json, '$.paper.id') "
                            "FROM paper_tombstones ORDER BY id")
        assert [r[0] for r in removed] == [old_id, admitted_id]
        assert not c.execute("PRAGMA foreign_key_check").fetchall()


def test_online_first_without_doi_can_gain_doi_but_other_doi_stays_separate(library):
    db, _, jid = library
    original = PaperMetadata(title="Study", authors=["Author"], online_date=START)
    pid, _ = db.upsert_paper(original, jid)
    final = original.model_copy(update={"doi": "10.1000/study", "issue_date": date(2026, 1, 1)})
    assert db.upsert_paper(final, jid) == (pid, False)
    assert db.upsert_paper(final.model_copy(update={"doi": "10.1000/other"}), jid)[1]
    assert db.upsert_paper(final.model_copy(update={"doi": "https://doi.org/10.1000/STUDY"}),
                           jid) == (pid, False)


@pytest.mark.parametrize("limited_again", [False, True])
def test_long_cooldown_keeps_first_page_and_next_journal(library, monkeypatch, limited_again):
    import time
    from contextlib import closing

    from eduecon_radar.services import search_queue

    db, journal, _ = library
    registry = load_profile_registry().profile(PROFILE).registry()
    second = registry.by_key("journal_of_labor_economics")
    queue = search_queue.SearchQueue(db)
    jid = queue.submit(PROFILE, (journal, second), START, START, False)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    calls = []

    def page(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            message = {"items": [{"DOI": "10.1000/one", "title": ["First study"]}],
                       "total-results": 2, "next-cursor": "next"}
        elif len(calls) == 2 or (limited_again and len(calls) == 3):
            if len(calls) == 2:
                queue.pause(jid)
            return httpx.Response(429, headers={"Retry-After": "120"})
        elif second.print_issn in request.url.path:
            message = {"items": [{"DOI": "10.1000/two", "title": ["Second study"]}]}
        else:
            message = {"items": []}
        return httpx.Response(200, json={"message": message})

    def job():
        with closing(queue.connect()) as conn:
            return dict(conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())

    monkeypatch.setattr(search_queue, "CrossrefClient", lambda: CrossrefClient(
        httpx.Client(transport=httpx.MockTransport(page))
    ))
    queue.step(job(), None)
    assert len(calls) == 2 and job()["phase"] == "paused:fetch"
    queue = search_queue.SearchQueue(db)
    queue.restart(jid)
    assert job()["due"] == now + 120 and "稍后自动继续" in job()["progress"]
    now += 121
    queue.step(job(), None)
    if limited_again:
        assert len(calls) == 3 and job()["due"] == now + 120
        now += 121
        queue.step(job(), None)
        assert all(any(issn in path for issn in second.issns) for path in calls[3:])
    assert job()["phase"] == "done"
    with db.connect() as conn:
        run = conn.execute("SELECT status,matched_paper_ids FROM sync_runs").fetchone()
        assert run["status"] == ("partial" if limited_again else "success")
        assert len(json.loads(run["matched_paper_ids"])) == 2


@pytest.mark.parametrize("failure", ["missing_cursor", "invalid_json", "missing_items", "short"])
def test_page_gap_keeps_prior_results_and_flags_incomplete_batch(library, failure):
    db, journal, _ = library
    items = [{"title": [f"Study {n}"], "DOI": f"10.1000/study{n}"} for n in range(100)]

    def page(request):
        if request.url.params["cursor"] == "*":
            message = {"items": items, "total-results": 110}
            if failure != "missing_cursor":
                message["next-cursor"] = "next"
        elif failure == "invalid_json":
            return httpx.Response(200, content=b"{")
        elif failure == "short":
            message = {"items": []}
        else:
            message = {}
        return httpx.Response(200, json={"message": message})

    with httpx.Client(transport=httpx.MockTransport(page)) as client:
        service = JournalSyncService(db, CrossrefClient(client), profile_id=PROFILE)
        result, = service.sync((journal,), since=START, until=START, per_journal_limit=None)
    assert result.inserted == 100
    assert result.query_errors
    with db.connect() as c:
        row = c.execute("SELECT status,matched_paper_ids FROM sync_runs").fetchone()
        assert row["status"] == "partial" and len(json.loads(row["matched_paper_ids"])) == 100


def test_later_index_supplies_abstract_and_distinct_no_doi_authors_are_retained():
    def page(request):
        same = {"DOI": "10.1000/work", "title": ["Title"]}
        if "created-date" in request.url.params["filter"]:
            same["abstract"] = "A late abstract"
        items = [same, *[{"title": ["Same"], "author": [{"family": author}]}
                         for author in ("A", "B")]]
        return httpx.Response(200, json={"message": {"items": items}})

    with httpx.Client(transport=httpx.MockTransport(page)) as client:
        papers = CrossrefClient(client).fetch("1111-2222", START, until=START)
    assert len(papers) == 3
    assert [p.abstract for p in papers if p.doi] == ["A late abstract"]


def test_bundled_source_priorities_are_isolated_from_callers():
    _, priorities = load_source_priorities()
    priorities.clear()
    assert "manual" in load_source_priorities()[1]


def test_successful_second_issn_cannot_hide_a_failed_first_issn(library):
    db, journal, _ = library
    client = SimpleNamespace()

    def fetch(issn, *args, **kwargs):
        if issn == journal.issns[0]:
            raise RuntimeError("source offline")
        client.last_fetch_stats = {"stopped_reason": "provider_exhausted"}
        return [_paper("retrieved")]

    client.fetch = fetch
    result, = JournalSyncService(db, client).sync(
        (journal,), since=START, until=START, per_journal_limit=None
    )
    assert result.inserted == 1
    with db.connect() as c:
        status, reason = c.execute("SELECT status,stopped_reason FROM sync_runs").fetchone()
        assert (status, reason) == ("partial", "provider_error")


def test_reverted_publication_date_keeps_current_source(library):
    db, _, jid = library
    for year in (2025, 2026, 2025):
        db.upsert_paper(_paper("revised-date", year), jid)
    with db.connect() as c:
        rows = c.execute(
            """SELECT p.issue_date, m.source_name FROM paper_metadata_provenance m
            JOIN papers p ON p.id=m.paper_id WHERE m.field_name='issue_date' AND m.is_current=1"""
        ).fetchall()
    assert [tuple(row) for row in rows] == [("2025-01-01", "crossref")]


def test_historical_source_doi_conflict_is_preserved_until_review(library):
    from eduecon_radar.services.abstract_enrichment import AbstractEnrichmentService
    from eduecon_radar.services.local_pipeline import sync_run_papers
    from eduecon_radar.services.reading_desk import to_ris
    from eduecon_radar.services.search_queue import SearchQueue

    db, journal, jid = library
    original = _paper("primary")
    other = _paper("other")
    pid, _ = db.upsert_paper(original, jid)
    record_human_reviews(db, profile_id=PROFILE, drafts={pid: ("uncertain", "saved note")})
    with db.connect() as c:
        c.execute(
            "UPDATE papers SET source_url=?,source_metadata_json=? WHERE id=?",
            (other.source_url, json.dumps(other.source_metadata), pid),
        )
        before = tuple(c.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone())
    original.abstract = "A newly returned abstract"
    run, result = _sync(db, journal, [original, other])
    assert result.unchanged == result.inserted == 1
    ensure_paper_statuses(db, run)
    item = sync_run_papers(db, run, paper_ids=(pid,))[0]
    assert item["source_doi_conflict"] and other.doi not in to_ris([item])
    assert original.doi in to_ris([item])
    stats = AbstractEnrichmentService(db).enrich_papers((pid,))
    assert stats.by_result_state == {"source_doi_conflict": 1}
    with pytest.raises(ValueError):
        SearchQueue(db).submit_paper_action(PROFILE, run, pid, "complete")
    with db.connect() as c:
        assert tuple(c.execute("SELECT * FROM papers WHERE id=?", (pid,)).fetchone()) == before
        assert tuple(c.execute(
            "SELECT human_decision,human_note FROM paper_profile_reviews WHERE paper_id=?", (pid,)
        ).fetchone()) == ("uncertain", "saved note")
