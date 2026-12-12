"""Recovery tests using a real temporary library/queue and offline provider doubles."""

import json
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from eduecon_radar.db import Database
from eduecon_radar.schemas import PaperMetadata
from eduecon_radar.services import pipeline_builder, profile_store, search_queue
from eduecon_radar.services.abstract_enrichment import (
    AbstractCandidate,
    AbstractEnrichmentService,
    AbstractRateLimited,
    AbstractSourceAdapter,
    AbstractTemporaryFailure,
)
from eduecon_radar.services.crossref import CrossrefClient
from eduecon_radar.services.local_pipeline import (
    ensure_paper_statuses,
    resumable_paper_ids,
    save_human_decisions,
    sync_run_papers,
)
from eduecon_radar.services.manual_abstract import save_manual_abstract
from eduecon_radar.services.migration_integrity import migrate_database
from eduecon_radar.services.profile_registry import load_profile_registry
from eduecon_radar.services.reading_desk import ReadingDesk, tracking_window, update_watch
from eduecon_radar.services.resilient_http import ResilientHttpClient
from eduecon_radar.services.search_queue import SearchQueue

PROFILE = "labor_economics"
DAY = date(2026, 11, 22)
SUMMARY = "This study estimates returns to education using longitudinal student data. " * 5


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "library.db")
    migrate_database(db.path, "production", dry_run=False)
    journal = load_profile_registry().profile(PROFILE).registry().by_key("labour_economics")
    return db, journal


def _batch(library, count):
    db, journal = library
    jid = db.upsert_journal(journal.as_journal_config())
    ids = [
        db.upsert_paper(
            PaperMetadata(title=f"Returns to education {i}", doi=f"10.1000/test{i}"), jid,
        )[0]
        for i in range(count)
    ]
    with db.connect() as conn:
        run = conn.execute(
            "INSERT INTO sync_runs(started_at,profile_id,matched_paper_ids,status)"
            " VALUES(?,?,?,'success')",
            (DAY.isoformat(), PROFILE, json.dumps(ids)),
        ).lastrowid
    ensure_paper_statuses(db, run)
    return run, ids


def _job(queue, jid):
    with closing(queue.connect()) as conn:
        return dict(conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())


def test_read_state_and_weekly_backfill_are_scoped_and_persistent(library):
    db, journal = library
    desk = ReadingDesk(db)
    paper = {"id": 8, "doi": "10.1000/read"}
    desk.mark_opened(PROFILE, paper)
    desk.mark_opened(PROFILE, paper)
    assert ReadingDesk(db).opened(PROFILE) == {8: paper["doi"]}
    assert not desk.opened("education_economics")
    assert not desk.shelf(PROFILE)
    desk.save_watch(PROFILE, [journal.journal_key], [], True, DAY)
    watch = desk.watch(PROFILE)
    queue = SearchQueue(db)
    first = update_watch(db, queue, PROFILE, watch, [journal], DAY)
    job = _job(queue, first)
    assert not json.loads(job["request"])["analyze"]
    with db.connect() as conn:
        run = conn.execute(
            "INSERT INTO sync_runs(started_at,status,profile_id,query_end_date) "
            "VALUES(?,?,?,?)", (job["started"], "success", PROFILE, DAY.isoformat()),
        ).lastrowid
    queue.update(first, phase="done", run_id=run)
    # A failed follow-up does not advance the frontier, nor does pending
    # abstract recovery prevent new daily updates.
    next_day = DAY + timedelta(days=1)
    second = update_watch(db, queue, PROFILE, watch, [journal], next_day)
    queue.update(second, phase="abstracts")
    week = DAY + timedelta(days=7)
    window = tracking_window(db, queue, PROFILE, watch, week)
    assert window[:2] == (DAY - timedelta(days=29), DAY)
    assert update_watch(db, queue, PROFILE, watch, [journal], week) != second


def test_watch_analysis_excludes_overlap_and_preserves_retry_series(library, monkeypatch):
    db, journal = library
    desk = ReadingDesk(db)
    desk.save_watch(PROFILE, [journal.journal_key], [], True, DAY, analyze=True)
    watch = desk.watch(PROFILE)
    queue = SearchQueue(db)

    def fetch(self, issn, since, limit, *, until):
        return [
            PaperMetadata(title="Fresh material", doi="10.1000/fresh", issue_date=DAY,
                          source_metadata={"ISSN": [issn]})
        ]

    monkeypatch.setattr(CrossrefClient, "fetch", fetch)
    first = update_watch(db, queue, PROFILE, watch, [journal], DAY)
    queue.step(_job(queue, first), None)
    one = _job(queue, first)
    assert one["phase"] == "analysis"
    assert len(json.loads(one["checkpoints"])["targets"]) == 1
    queue.update(first, phase="done")
    tomorrow = DAY + timedelta(days=1)
    second = update_watch(db, queue, PROFILE, watch, [journal], tomorrow)
    queue.step(_job(queue, second), None)
    two = _job(queue, second)
    assert two["phase"] == "done" and "新收 0 篇" in two["progress"]
    original = queue.retrieval_request(PROFILE, two["run_id"])
    assert original["series"] == watch["series"] and original["job_id"] == second
    with db.connect() as conn:
        conn.execute("UPDATE sync_runs SET status='partial' WHERE id=?", (two["run_id"],))
    retry = update_watch(db, queue, PROFILE, watch, [journal], tomorrow, retry_partial=True)
    assert not json.loads(_job(queue, retry)["request"])["analyze"]
    queue.step(_job(queue, retry), None)
    assert tracking_window(db, queue, PROFILE, watch, tomorrow)[1] == tomorrow


def test_watch_queues_newcomers_and_new_abstract_only_once(library, monkeypatch):
    db, journal = library
    run, (old, seen) = _batch(library, 2)
    profile_store.record_assessment(
        db, profile_id=PROFILE, paper_id=old, source_run_id=run,
        classification={"decision": "relevant", "screening_basis": "title_only"},
        model_name="test", prompt_version="test",
    )
    desk = ReadingDesk(db)
    desk.save_watch(PROFILE, [journal.journal_key], [], True, DAY, analyze=True)
    watch = desk.watch(PROFILE)
    queue = SearchQueue(db)

    def fetch(self, issn, since, limit, *, until):
        return [
            PaperMetadata(
                title=f"Returns to education {i}", doi=f"10.1000/test{i}", issue_date=DAY,
                abstract=SUMMARY if i != 1 else None,
                source_metadata={"ISSN": [issn], "DOI": f"10.1000/test{i}"},
            ) for i in range(3)
        ]

    monkeypatch.setattr(CrossrefClient, "fetch", fetch)
    first = update_watch(db, queue, PROFILE, watch, [journal], DAY)
    queue.step(_job(queue, first), None)
    job = _job(queue, first)
    assert job["phase"] == "analysis"
    with db.connect() as conn:
        new = conn.execute("SELECT id FROM papers WHERE doi='10.1000/test2'").fetchone()[0]
    assert set(json.loads(job["checkpoints"])["targets"]) == {new, old}
    calls = []
    monkeypatch.setattr(
        search_queue, "load_profile_registry", lambda *a, **kw: load_profile_registry()
    )
    monkeypatch.setattr(
        search_queue, "build_local_pipeline_services",
        lambda *_a, **_k: SimpleNamespace(enrichment=None),
    )
    monkeypatch.setattr(
        search_queue, "translate_titles_for_paper_ids",
        lambda db, rid, ids, svc: calls.extend(ids),
    )
    monkeypatch.setattr(
        search_queue, "process_batch", lambda db, rid, ids, svc: calls.extend(ids)
    )
    cfg = SimpleNamespace(
        deepseek_api_key="nonempty", profiles_root=None, journal_catalog_path=None,
    )
    queue.step(job, cfg)
    assert sorted(calls) == sorted([new, old] * 2) and seen not in calls
    queue.update(first, phase="done")
    tomorrow = DAY + timedelta(days=1)
    second = update_watch(db, queue, PROFILE, watch, [journal], tomorrow)
    queue.step(_job(queue, second), None)
    assert _job(queue, second)["phase"] == "done"


@pytest.mark.parametrize("late_success", [True, False])
def test_late_provider_keeps_manual_source_and_translation_state(library, late_success):
    db, _ = library
    run, (pid,) = _batch(library, 1)
    save_human_decisions(db, run, {pid: ("uncertain", "review note")})

    class LateSource(AbstractSourceAdapter):
        source_name = "crossref"

        def fetch(self, paper, context=None):
            save_manual_abstract(db, pid, "A manual abstract", "https://example.org/source")
            if late_success:
                return AbstractCandidate(SUMMARY, self.source_name, raw_doi=paper.doi)
            raise AbstractRateLimited("please wait", http_status=429, retry_after=60)

    stats = AbstractEnrichmentService(db, adapters=[LateSource()]).enrich_papers((pid,))
    assert not stats.enriched and not stats.failed
    paper = sync_run_papers(db, run)[0]
    assert paper["abstract"] == "A manual abstract" and paper["reviewer_notes"] == "review note"
    meta = paper["source_metadata"]
    assert meta["abstract_source"] == "manual"
    assert meta["abstract_manual_url"] == "https://example.org/source"
    assert meta["abstract_translation_provenance"]["status"] == "stale"


def test_cooldown_then_timeout_and_restart_complete_without_ai(library, monkeypatch):
    db, _ = library
    run, (pid,) = _batch(library, 1)
    now = [datetime(2026, 11, 1, tzinfo=UTC).timestamp()]
    monkeypatch.setattr(search_queue, "time", SimpleNamespace(time=lambda: now[0]))
    events = []

    class Source(AbstractSourceAdapter):
        source_name = "crossref"

        def fetch(self, paper, context=None):
            events.append(paper.paper_id)
            if len(events) == 1:
                raise AbstractRateLimited("please wait", http_status=429, retry_after=180)
            if len(events) == 2:
                raise AbstractTemporaryFailure("timeout")
            return AbstractCandidate(SUMMARY, self.source_name, raw_doi=paper.doi)

    def create(*_):
        return AbstractEnrichmentService(
            db, adapters=[Source()], clock=lambda: datetime.fromtimestamp(now[0], UTC)
        )

    monkeypatch.setattr(pipeline_builder, "build_enrichment_service", create)
    monkeypatch.setattr(
        search_queue, "build_local_pipeline_services", lambda *_a, **_k: pytest.fail()
    )
    queue = SearchQueue(db)
    assert not queue.submit_abstracts("education_economics", run)
    jid = queue.submit_abstracts(PROFILE, run, paper_ids=(pid,))
    assert queue.submit_abstracts(PROFILE, run) == jid
    assert queue.retrieval_request(PROFILE, run) is None
    cfg = SimpleNamespace(deepseek_api_key="nonempty")
    queue.step(_job(queue, jid), cfg)
    delayed = _job(queue, jid)
    assert delayed["phase"] == "abstracts"
    assert delayed["due"] == now[0] + 180
    queue = SearchQueue(db)
    queue.step(delayed, cfg)
    assert len(events) == 1
    now[0] = delayed["due"]
    queue.step(_job(queue, jid), cfg)
    now[0] = _job(queue, jid)["due"]
    queue.step(_job(queue, jid), cfg)
    queue.step(_job(queue, jid), cfg)
    assert len(events) == 3 and _job(queue, jid)["phase"] == "done"
    assert "已补摘要，待分析 1 篇" in _job(queue, jid)["progress"]
    assert sync_run_papers(db, run)[0]["abstract"].strip() == SUMMARY.strip()
    assert queue.submit_abstracts(PROFILE, run) is None


def test_missing_retry_reaches_eleventh_paper_in_one_pass(library, monkeypatch):
    db, _ = library
    run, ids = _batch(library, 11)
    calls = []
    builders = []

    class Source(AbstractSourceAdapter):
        source_name = "crossref"

        def fetch(self, paper, context=None):
            calls.append(paper.paper_id)
            if paper.paper_id == ids[-1]:
                return AbstractCandidate(SUMMARY, self.source_name, raw_doi=paper.doi)

    def create(*_):
        builders.append(1)
        return AbstractEnrichmentService(db, adapters=[Source()])

    monkeypatch.setattr(pipeline_builder, "build_enrichment_service", create)
    queue = SearchQueue(db)
    jid = queue.submit_abstracts(PROFILE, run)
    for _ in range(12):
        queue.step(_job(queue, jid), SimpleNamespace(deepseek_api_key=None))
    assert calls == ids and len(builders) == 1
    assert _job(queue, jid)["phase"] == "done"
    assert "仍缺摘要 10 篇" in _job(queue, jid)["progress"]
    assert sync_run_papers(db, run)[-1]["abstract"].strip() == SUMMARY.strip()


def test_explicit_continue_resumes_spent_retry_and_deduplicates_overlapping_runs(
    library, monkeypatch
):
    db, _ = library
    run, (retry, reviewed, done, fresh) = _batch(library, 4)
    save_human_decisions(db, run, {reviewed: ("related", "my note")})
    with db.connect() as conn:
        conn.execute(
            "UPDATE paper_processing_status SET status='needs_retry',attempts=3 WHERE paper_id=?",
            (retry,),
        )
        conn.execute(
            "UPDATE paper_processing_status SET status='classified',stage='complete' "
            "WHERE paper_id=?", (done,),
        )
        another = conn.execute(
            "INSERT INTO sync_runs(started_at,profile_id,matched_paper_ids,status)"
            " VALUES(?,?,?,'success')",
            ((DAY + timedelta(days=1)).isoformat(), PROFILE, json.dumps([retry, fresh])),
        ).lastrowid
    ensure_paper_statuses(db, another)
    queue = SearchQueue(db)
    assert not queue.submit_analysis("education_economics", run, [retry])
    assert not queue.submit_analysis(PROFILE, run, [reviewed, done])
    jid = queue.submit_analysis(PROFILE, run, [reviewed, retry, done, retry])
    assert jid and queue.submit_analysis(PROFILE, run, [retry]) == jid
    queue.pause(jid)
    assert queue.submit_analysis(PROFILE, another, [retry]) == jid
    second = queue.submit_analysis(PROFILE, another, [retry, fresh])
    assert second != jid
    assert json.loads(_job(queue, second)["checkpoints"])["targets"] == [fresh]
    calls = []

    def process(db, rid, ids, services):
        calls.append((rid, ids))
        with db.connect() as conn:
            conn.execute(
                "UPDATE paper_processing_status SET status='classified',stage='complete',"
                "attempts=attempts+1 WHERE sync_run_id=? AND paper_id=?", (rid, ids[0]),
            )

    monkeypatch.setattr(
        search_queue, "load_profile_registry", lambda *a, **kw: load_profile_registry()
    )
    monkeypatch.setattr(
        search_queue, "build_local_pipeline_services",
        lambda *_a, **_k: SimpleNamespace(enrichment=None),
    )
    monkeypatch.setattr(search_queue, "translate_titles_for_paper_ids", lambda *_: None)
    monkeypatch.setattr(search_queue, "process_batch", process)
    cfg = SimpleNamespace(
        deepseek_api_key="nonempty", profiles_root=None, journal_catalog_path=None,
    )
    queue = SearchQueue(db)
    queue.restart(jid)
    for job in (jid, second):
        queue.step(_job(queue, job), cfg)
        queue.step(_job(queue, job), cfg)
        assert queue.status(job)["phase"] == "done"
    assert calls == [(run, (retry,)), (another, (fresh,))]
    assert not queue.submit_analysis(PROFILE, run, (retry,))
    papers = sync_run_papers(db, run)
    assert papers[0]["processing"]["attempts"] == 4
    assert papers[1]["reviewer_notes"] == "my note"


def test_title_maintenance_runs_once_without_claiming_screening(library, monkeypatch):
    db, _ = library
    run, ids = _batch(library, 2)
    queue = SearchQueue(db)
    job = queue.submit_titles(PROFILE, run)
    assert queue.submit_titles(PROFILE, run) == job
    assert queue.submit_analysis(PROFILE, run, ids) != job
    calls = []

    def translate(_db, rid, selected, services):
        calls.append((rid, selected))
        return {"translated": 2, "pending": 0, "failed": 0}

    monkeypatch.setattr(
        search_queue, "load_profile_registry", lambda *a, **kw: load_profile_registry()
    )
    monkeypatch.setattr(search_queue, "translate_titles_for_paper_ids", translate)
    monkeypatch.setattr(search_queue, "build_local_pipeline_services",
                        lambda *_a, **_k: SimpleNamespace(enrichment=None))
    cfg = SimpleNamespace(deepseek_api_key="offline", profiles_root=None, journal_catalog_path=None)
    SearchQueue(db).step(_job(queue, job), cfg)
    assert calls == [(run, tuple(ids))]
    assert "补译标题 2 篇" in queue.status(job)["progress"]


@pytest.mark.parametrize("action", ["translate", "rescreen"])
def test_single_paper_action_is_scoped_and_not_repeated_after_pause(library, monkeypatch, action):
    db, _ = library
    run, (pid,) = _batch(library, 1)
    save_human_decisions(db, run, {pid: ("related", "keep this")})
    queue = SearchQueue(db)
    with pytest.raises(ValueError):
        queue.submit_paper_action("education_economics", run, pid, action)
    job = queue.submit_paper_action(PROFILE, run, pid, action)
    assert SearchQueue(db).submit_paper_action(PROFILE, run, pid, action) == job
    opposite = "translate" if action == "rescreen" else "rescreen"
    with pytest.raises(ValueError, match="正在处理其他请求"):
        queue.submit_paper_action(PROFILE, run, pid, opposite)
    calls = []

    def apply(_db, rid, paper, services):
        calls.append((rid, paper))
        queue.pause(job)
        return {"status": "classified", "translated": True}

    monkeypatch.setattr(
        search_queue, "load_profile_registry", lambda *a, **kw: load_profile_registry()
    )
    monkeypatch.setattr(search_queue, "build_local_pipeline_services",
                        lambda *_a, **_k: SimpleNamespace(enrichment=None))
    name = "retranslate_abstract" if action == "translate" else "rescreen_paper"
    monkeypatch.setattr(search_queue, name, apply)
    cfg = SimpleNamespace(deepseek_api_key="offline", profiles_root=None, journal_catalog_path=None)
    SearchQueue(db).step(_job(queue, job), cfg)
    queue.restart(job)
    assert calls == [(run, pid)] and queue.status(job)["phase"] == "done"
    paper = sync_run_papers(db, run)[0]
    assert (paper["human_decision"], paper["reviewer_notes"]) == ("related", "keep this")


def test_manual_abstract_reopens_only_selected_changed_guidance(library):
    db, _ = library
    run, ids = _batch(library, 4)
    selected, untouched, unchanged, reviewed = ids
    other = "education_economics"
    with db.connect() as conn:
        second = conn.execute(
            "INSERT INTO sync_runs(started_at,profile_id,matched_paper_ids,status)"
            " VALUES(?,?,?,'success')", (DAY.isoformat(), other, json.dumps(ids)),
        ).lastrowid
    ensure_paper_statuses(db, second)
    for index, pid in enumerate(ids):
        title = f"Returns to education {index}"
        profile_store.record_assessment(
            db, profile_id=PROFILE, paper_id=pid, source_run_id=run,
            classification={"decision": "relevant", "screening_basis": "title_only"},
            model_name="test", prompt_version="test",
            input_fingerprint=profile_store.assessment_fingerprint(PROFILE, "test", title, None),
        )
    with db.connect() as conn:
        conn.execute(
            "UPDATE paper_processing_status SET status='classified',stage='title_only_screening'"
        )
    save_human_decisions(db, run, {reviewed: ("related", "keep")})
    for pid in (selected, untouched, reviewed):
        save_manual_abstract(db, pid, SUMMARY)
    assert selected in resumable_paper_ids(db, run)
    queue = SearchQueue(db)
    jid = queue.submit_analysis(PROFILE, run, [selected, unchanged, reviewed])
    assert json.loads(_job(queue, jid)["checkpoints"])["targets"] == [selected]
    with db.connect() as conn:
        pending = conn.execute(
            "SELECT sync_run_id,paper_id FROM paper_processing_status WHERE status='pending'"
        ).fetchall()
    assert [tuple(row) for row in pending] == [(run, selected)]
    assert sync_run_papers(db, run)[-1]["reviewer_notes"] == "keep"


def test_metadata_watch_rotates_free_lookups_with_restart_and_no_phantom_discoveries(
    library, monkeypatch
):
    db, journal = library
    cfg = SimpleNamespace(
        project_root=Path(__file__).resolve().parents[1],
        deepseek_api_key="must-not-be-used", openalex_api_key="must-not-be-used",
    )
    calls = []
    current = DAY

    class Clock(date):
        @classmethod
        def today(cls):
            return current

    def fetch(self, issn, since, limit, *, until):
        if until != DAY:
            return []
        return [
            PaperMetadata(
                title=f"Labor market outcomes {n}", doi=f"10.1000/new{n}", issue_date=DAY,
                source_metadata={"ISSN": [issn], "DOI": f"10.1000/new{n}"},
            ) for n in range(8)
        ]

    def lookup(client, url, **kwargs):
        assert client.max_retries == 0
        params = kwargs.get("params", {})
        assert "api_key" not in params and "search" not in params
        calls.append((url, params))
        if "openalex" in url:
            assert params["filter"].startswith("doi:")
            return {"results": []}
        assert "crossref.org/works/" in url
        if "new0" in url:
            return {"message": {"DOI": "10.1000/new0", "abstract": SUMMARY}}
        return {"message": {}}

    monkeypatch.setattr(search_queue, "date", Clock)
    monkeypatch.setattr(CrossrefClient, "fetch", fetch)
    monkeypatch.setattr(ResilientHttpClient, "get_json", lookup)
    monkeypatch.setattr(
        search_queue, "build_local_pipeline_services", lambda *_a, **_k: pytest.fail()
    )
    queue = SearchQueue(db)

    def submit(day, series="watch"):
        jid = queue.submit(PROFILE, [journal], day, day, False, series=series)
        queue.step(_job(queue, jid), cfg)
        return jid

    def finish(jid):
        for _ in range(7):
            if queue.status(jid)["phase"] == "done":
                return
            queue.step(_job(queue, jid), cfg)
        pytest.fail("The watch must stop once the bounded DOI checks finish")

    first = submit(DAY)
    job = _job(queue, first)
    assert job["phase"] == "abstracts"
    assert len(json.loads(job["checkpoints"])["missing"]) == 5
    queue.step(job, cfg)
    queue.pause(first)
    queue = SearchQueue(db)
    queue.restart(first)
    finish(first)
    assert len(calls) == 10
    assert "新收 8 篇" in queue.status(first)["progress"]
    assert "补到公开摘要 1 篇" in queue.status(first)["progress"]
    papers = sync_run_papers(db, job["run_id"])
    assert papers[0]["abstract_source"] == "crossref"
    provenance = papers[0]["source_metadata"]["abstract_provenance"]
    assert provenance["retrieved_at"] and provenance["raw_doi"] == "10.1000/new0"
    assert queue.submit(PROFILE, [journal], DAY, DAY, False, series="watch") == first
    # A change of subscription cannot buy another five lookups on the same day.
    finish(submit(DAY, "changed"))
    assert len(calls) == 10
    # An empty update can check an older omission without adding it to the new run.
    current = DAY + timedelta(days=1)
    follow = submit(current)
    finish(follow)
    assert len(calls) == 16
    assert "新收 0 篇" in queue.status(follow)["progress"]
    assert not sync_run_papers(db, queue.status(follow)["run_id"])
    assert len({params["filter"] for url, params in calls if "openalex" in url}) == 8
    current += timedelta(days=1)
    finish(submit(current))
    assert len(calls) == 16
    assert not queue.active(PROFILE)


def test_free_watch_respects_retry_after_across_restarts_and_suppresses_partial_runs(
    library, monkeypatch
):
    db, journal = library
    cfg = SimpleNamespace(project_root=Path(__file__).resolve().parents[1], deepseek_api_key="x")
    calls = []
    failed = False

    def fetch(self, issn, since, limit, *, until):
        if failed:
            raise httpx.ReadTimeout("offline")
        return [
            PaperMetadata(
                title=f"Digital skills and salaries {i}", doi=f"10.1000/skill{i}",
                source_metadata={"ISSN": [issn], "DOI": f"10.1000/skill{i}"},
            ) for i in range(2)
        ]

    def lookup(client, url, **kwargs):
        calls.append(url)
        if "openalex" in url:
            httpx.Response(
                429, request=httpx.Request("GET", url), headers={"Retry-After": "300"},
            ).raise_for_status()
        return {"message": {}}

    monkeypatch.setattr(CrossrefClient, "fetch", fetch)
    monkeypatch.setattr(ResilientHttpClient, "get_json", lookup)
    queue = SearchQueue(db)
    job_id = queue.submit(PROFILE, [journal], DAY, DAY, False, series="watch")
    queue.step(_job(queue, job_id), cfg)
    copied = _job(queue, job_id)
    queue.step(copied, cfg)
    queue = SearchQueue(db)
    # Simulate a crash after the provider call, before its queue checkpoint.
    queue.update(job_id, checkpoints=copied["checkpoints"])
    for _ in range(3):
        queue.step(_job(queue, job_id), cfg)
    assert sum("openalex" in url for url in calls) == 1
    assert sum("crossref" in url for url in calls) == 2
    assert "来源暂不可用 2 篇" in queue.status(job_id)["progress"]
    assert "仍缺摘要" not in queue.status(job_id)["progress"]
    failed = True
    tomorrow = DAY + timedelta(days=1)
    second = queue.submit(PROFILE, [journal], DAY, tomorrow, False, series="watch")
    queue.step(_job(queue, second), cfg)
    assert "稍后重查" in queue.status(second)["progress"]
    queue = SearchQueue(db)
    queue.step(_job(queue, second), cfg)
    assert queue.status(second)["phase"] == "done"
    assert "未完整" in queue.status(second)["progress"]
    watch = {"series": "watch", "start": DAY.isoformat()}
    _, frontier, latest = tracking_window(db, queue, PROFILE, watch, tomorrow)
    assert latest["status"] == "partial" and frontier == DAY
    assert len(calls) == 3
