"""Durable, local work queue for searches explicitly submitted in the workbench.

The queue is a sibling of its paper database. Provider keys never enter the queue.
A separate SQLite writer lock is released by the OS on process exit. Checkpoints
remain readable while a provider call is running.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import asdict
from datetime import UTC, date, datetime

from eduecon_radar.config import Settings
from eduecon_radar.db import Database
from eduecon_radar.services import profile_store
from eduecon_radar.services.crossref import CrossrefClient
from eduecon_radar.services.deepseek import BATCH_REQUEST_LIMIT, limit_batch_requests
from eduecon_radar.services.doi import canonicalize_doi, source_doi_conflict
from eduecon_radar.services.journal_registry import RegistryJournal
from eduecon_radar.services.journal_sync import JournalSyncResult, JournalSyncService
from eduecon_radar.services.local_pipeline import (
    RESUMABLE_PROCESSING_STATUSES,
    ensure_paper_statuses,
    process_batch,
    rescreen_paper,
    retranslate_abstract,
    sync_run_papers,
    translate_titles_for_paper_ids,
)
from eduecon_radar.services.paper_lifecycle_state import usable_translation_sql
from eduecon_radar.services.pipeline_builder import build_local_pipeline_services
from eduecon_radar.services.profile_registry import load_profile_registry
from eduecon_radar.services.resilient_http import parse_datetime

LOG = logging.getLogger(__name__)
_threads = {}
_guard = threading.Lock()
_wake = threading.Event()
WATCH_ABSTRACT_LIMIT = 5


def _combine_attempts(first: JournalSyncResult, last: JournalSyncResult) -> JournalSyncResult:
    """Keep every matched paper, even when a different page fails on the retry."""
    for field in (
        "paper_ids",
        "matched_paper_ids",
        "inserted_paper_ids",
        "updated_paper_ids",
        "unchanged_paper_ids",
        "duplicate_paper_ids",
    ):
        setattr(last, field, list(dict.fromkeys([*getattr(first, field), *getattr(last, field)])))
    inserted = set(last.inserted_paper_ids)
    last.updated_paper_ids = [i for i in last.updated_paper_ids if i not in inserted]
    changed = inserted.union(last.updated_paper_ids)
    last.unchanged_paper_ids = [i for i in last.unchanged_paper_ids if i not in changed]
    last.inserted = len(last.inserted_paper_ids)
    last.updated = len(last.updated_paper_ids)
    last.unchanged = len(last.unchanged_paper_ids)
    for field in (
        "pages_requested",
        "raw_candidate_count",
        "provider_returned_count",
        "normalized_count",
        "found_count",
        "found",
    ):
        setattr(last, field, getattr(first, field) + getattr(last, field))
    return last


class SearchQueue:
    def __init__(self, database: Database):
        self.db = database
        self.path = database.path.with_suffix(database.path.suffix + ".jobs.sqlite")
        self._enrichers = {}

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY, profile TEXT NOT NULL, request TEXT NOT NULL,
                started TEXT NOT NULL UNIQUE, phase TEXT NOT NULL DEFAULT 'fetch',
                run_id INTEGER, due REAL NOT NULL DEFAULT 0, failures INTEGER DEFAULT 0,
                progress TEXT DEFAULT '等待检索', checkpoints TEXT DEFAULT '{}')""")
        return conn

    def submit(self, profile_id, journals, since, until, analyze, *, series=None, retry_after=0):
        request = json.dumps(
            {
                "profile": profile_id,
                "journals": [asdict(j) for j in journals],
                "since": since.isoformat(),
                "until": until.isoformat(),
                "analyze": analyze,
                **({"series": series} if series else {}),
            },
            sort_keys=True,
        )
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT id FROM jobs WHERE request=? AND phase!='done' AND phase!='abstracts'",
                (request,)
            ).fetchone()
            if series:
                existing = conn.execute(
                    "SELECT id FROM jobs WHERE profile=? AND json_extract(request,'$.series')=? "
                    "AND (phase LIKE '%fetch' OR (json_extract(request,'$.until')=? AND id>?)) "
                    "ORDER BY id DESC",
                    (profile_id, series, until.isoformat(), retry_after),
                ).fetchone()
            if existing:
                return existing["id"]
            cursor = conn.execute(
                "INSERT INTO jobs(profile,request,started) VALUES(?,?,?)",
                (profile_id, request, datetime.now(UTC).isoformat()),
            )
            _wake.set()
            return cursor.lastrowid

    @staticmethod
    def _unclaimed_analysis(conn, profile_id, run_id, targets):
        """Reserve once per direction and paper, even across overlapping searches."""
        for active in conn.execute(
            "SELECT id,run_id,checkpoints FROM jobs WHERE profile=? AND phase LIKE '%analysis'",
            (profile_id,),
        ):
            claimed = json.loads(active["checkpoints"]).get("targets")
            if claimed is None and active["run_id"] == run_id:  # older whole-run queue
                return (), active["id"]
            busy = set(claimed or ())
            targets = tuple(pid for pid in targets if pid not in busy)
            if not targets:
                return (), active["id"]
        return targets, None

    def submit_paper_action(self, profile_id, run_id, paper_id, action):
        """Explicit requests can revisit a reviewed paper without changing its review."""
        if action not in {"complete", "translate", "rescreen"}:
            raise ValueError("Unknown reading action")
        paper = self._action_paper(profile_id, run_id, paper_id)
        if not paper:
            raise ValueError("Paper requires verification")
        return self._submit_action(profile_id, run_id, paper["started_at"], action, paper_id)

    def submit_titles(self, profile_id, run_id):
        with self.db.connect() as conn:
            run = conn.execute(
                "SELECT started_at FROM sync_runs WHERE id=? AND profile_id=?", (run_id, profile_id)
            ).fetchone()
        if run:
            return self._submit_action(profile_id, run_id, run["started_at"], "titles")
        return None

    def _submit_action(self, profile_id, run_id, origin, action, paper_id=None):
        request = json.dumps({"origin": origin, "action": action, "analyze": True})
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if paper_id is not None:
                _, owner = self._unclaimed_analysis(conn, profile_id, run_id, (paper_id,))
                if owner:
                    previous = conn.execute(
                        "SELECT json_extract(request,'$.action') FROM jobs WHERE id=?", (owner,)
                    ).fetchone()[0]
                    if previous == action or (previous is None and action == "complete"):
                        return owner
                    raise ValueError("这篇论文正在处理其他请求，请完成后再试")
                targets = [paper_id]
                message = "正在后台处理这篇论文，可以继续阅读"
            else:
                owner = conn.execute(
                    "SELECT id FROM jobs WHERE profile=? AND run_id=? AND request=? "
                    "AND phase LIKE '%analysis'", (profile_id, run_id, request)
                ).fetchone()
                if owner:
                    return owner["id"]
                targets = []  # Never reserve papers for screening during title-only maintenance.
                message = "正在后台补译标题，可以继续阅读"
            cursor = conn.execute(
                "INSERT INTO jobs(profile,request,started,phase,run_id,checkpoints,progress) "
                "VALUES(?,?,?,'analysis',?,?,?)",
                (profile_id, request, datetime.now(UTC).isoformat(), run_id,
                 json.dumps({"targets": targets}), message),
            )
            _wake.set()
            return cursor.lastrowid

    def _action_paper(self, profile_id, run_id, paper_id):
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT sr.started_at,p.doi,p.source_metadata_json FROM sync_runs sr "
                "JOIN paper_processing_status ps ON ps.sync_run_id=sr.id "
                "JOIN papers p ON p.id=ps.paper_id WHERE sr.profile_id=? AND sr.id=? AND p.id=?",
                (profile_id, run_id, paper_id),
            ).fetchone()
        if row and not source_doi_conflict(
            row["doi"], json.loads(row["source_metadata_json"] or "{}")
        ):
            return row
        return None

    def submit_analysis(self, profile_id, run_id, paper_ids):
        """Resume only unfinished work explicitly selected in this direction."""
        ids = tuple(dict.fromkeys(paper_ids))
        if not ids:
            return None
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT ps.paper_id,ps.status,ps.attempts,ps.updated_at,sr.started_at
                   FROM json_each(?) ids JOIN paper_processing_status ps ON ps.paper_id=ids.value
                   JOIN sync_runs sr ON sr.id=ps.sync_run_id
                   WHERE sr.id=? AND sr.profile_id=? AND ps.human_decision='undecided'
                   ORDER BY ps.attempts,ids.key""", (json.dumps(ids), run_id, profile_id),
            ).fetchall()
        # Today's abstract may differ from the material previously classified.
        # Ask the same input-fingerprint check that determines the UI's status.
        classified = tuple(r["paper_id"] for r in rows if r["status"] == "classified")
        changed = {
            paper["id"] for paper in sync_run_papers(
                self.db, run_id, paper_ids=classified, summary_only=True
            ) if paper["processing"]["status"] == "pending"
        }
        baseline = {r["paper_id"]: r["attempts"] for r in rows
                    if r["status"] in RESUMABLE_PROCESSING_STATUSES or r["paper_id"] in changed}
        targets = profile_store.needs_analysis(self.db, profile_id, tuple(baseline))
        if not targets:
            return None
        with closing(self.connect()) as conn, conn:
            if changed:
                conn.execute("ATTACH DATABASE ? AS library", (str(self.db.path.resolve()),))
            conn.execute("BEGIN IMMEDIATE")
            targets, owner = self._unclaimed_analysis(conn, profile_id, run_id, targets)
            if not targets:
                return owner
            if reset := changed.intersection(targets):
                conn.executemany(
                    """UPDATE library.paper_processing_status SET status='pending',stage='pending',
                    updated_at=? WHERE sync_run_id=? AND paper_id=? AND status='classified'
                    AND human_decision='undecided' AND updated_at=?""",
                    [(datetime.now(UTC).isoformat(), run_id, r["paper_id"], r["updated_at"])
                     for r in rows if r["paper_id"] in reset],
                )
            # Keep cumulative paper attempts intact. A user-initiated continuation
            # gets a bounded retry even when a previous job used up its retries.
            state = {"targets": targets, "baseline": {p: baseline[p] for p in targets}}
            request = {"origin": rows[0]["started_at"], "analyze": True}
            cursor = conn.execute(
                "INSERT INTO jobs(profile,request,started,phase,run_id,checkpoints,progress) "
                "VALUES(?,?,?,'analysis',?,?,?)",
                (profile_id, json.dumps(request), datetime.now(UTC).isoformat(), run_id,
                 json.dumps(state), f"准备继续整理 {len(targets)} 篇论文"),
            )
            _wake.set()
            return cursor.lastrowid

    def submit_abstracts(self, profile_id, run_id, *, paper_ids=None):
        """Retry public sources in the background, without opting into model requests."""
        with self.db.connect() as conn:
            run = conn.execute(
                "SELECT started_at FROM sync_runs WHERE id=? AND profile_id=?", (run_id, profile_id)
            ).fetchone()
            if not run:
                return None
            rows = conn.execute(
                "SELECT p.id FROM paper_processing_status ps JOIN papers p ON p.id=ps.paper_id "
                "WHERE ps.sync_run_id=? AND length(trim(coalesce(p.abstract,'')))=0 "
                "AND coalesce(json_extract(p.source_metadata_json,'$.abstract_enrichment.status'),"
                "'')!='not_applicable' "
                "ORDER BY json_extract(p.source_metadata_json,"
                "'$.abstract_enrichment.last_attempt_at'),p.id", (run_id,),
            ).fetchall()
        selected = set(paper_ids) if paper_ids is not None else None
        missing = [r[0] for r in rows if selected is None or r[0] in selected]
        if not missing:
            return None
        request = json.dumps({"origin": run["started_at"], "analyze": False})
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for active in conn.execute(
                "SELECT id,checkpoints FROM jobs WHERE profile=? AND run_id=? AND request=? "
                "AND phase LIKE '%abstracts'", (profile_id, run_id, request),
            ):
                queued = set(json.loads(active["checkpoints"])["missing"])
                missing = [p for p in missing if p not in queued]
                if not missing:
                    return active["id"]
            cursor = conn.execute(
                "INSERT INTO jobs(profile,request,started,phase,run_id,checkpoints,progress) "
                "VALUES(?,?,?,'abstracts',?,?,?)",
                (profile_id, request, datetime.now(UTC).isoformat(), run_id,
                 json.dumps({"missing": missing}), f"正在查找 {len(missing)} 篇公开摘要"),
            )
            _wake.set()
            return cursor.lastrowid

    def retrieval_request(self, profile_id, run_id):
        """Retrieve the journals and dates actually submitted, including custom journals."""
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT id,request FROM jobs WHERE profile=? AND run_id=? "
                "AND json_type(request,'$.journals')='array' ORDER BY id DESC LIMIT 1",
                (profile_id, run_id),
            ).fetchone()
        return dict(json.loads(row["request"]), job_id=row["id"]) if row else None

    def latest(self, profile):
        if not self.path.exists():
            return None
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT id,phase,progress,run_id FROM jobs WHERE profile=? "
                "ORDER BY id DESC LIMIT 1",
                (profile,),
            ).fetchone()
            return dict(row) if row else None

    def status(self, job_id):
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT id,phase,progress,run_id FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def active(self, profile):
        if not self.path.exists():
            return []
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT id,phase,progress,run_id FROM jobs WHERE profile=? AND phase!='done' "
                "ORDER BY id DESC",
                (profile,),
            ).fetchall()
        return [dict(row) for row in rows]

    def paused(self, job_id):
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT phase FROM jobs WHERE id=?", (job_id,)).fetchone()
        return row["phase"].startswith("paused:")

    def pause(self, job_id):
        with closing(self.connect()) as conn, conn:
            conn.execute(
                "UPDATE jobs SET phase='paused:'||phase WHERE id=? "
                "AND phase IN ('fetch','analysis','abstracts')",
                (job_id,),
            )

    def update(self, job, **values):
        assignments = ",".join(f"{field}=?" for field in values)
        with closing(self.connect()) as conn, conn:
            conn.execute(
                f"UPDATE jobs SET {assignments} WHERE id=? AND phase NOT LIKE 'paused:%'",
                (*values.values(), job),
            )

    def checkpoint(self, job_id, phase, state, *, retry_at=None):
        # An in-flight source request can finish after Pause was clicked. Save its
        # result without changing the user's requested phase or starting more work.
        with closing(self.connect()) as conn, conn:
            conn.execute(
                "UPDATE jobs SET checkpoints=?,due=coalesce(?,due),progress=coalesce(?,progress) "
                "WHERE id=? AND phase IN (?,?)",
                (json.dumps(state), retry_at,
                 "来源暂限访问，已保留进度，稍后自动继续" if retry_at else None,
                 job_id, phase, "paused:" + phase),
            )

    def restart(self, job_id):
        with closing(self.connect()) as conn, conn:
            conn.execute(
                "UPDATE jobs SET phase=substr(phase,instr(phase,':')+1),"
                "due=CASE WHEN phase='paused:fetch' THEN due ELSE 0 END,failures=0 "
                "WHERE id=? AND (phase LIKE 'paused:%' OR phase LIKE 'attention:%')",
                (job_id,),
            )
        _wake.set()

    def start(self, settings):
        if not self.path.exists():
            return
        with _guard:
            thread = _threads.get(self.path)
            if thread is not None and thread.is_alive():
                return
            with closing(self.connect()) as conn:
                if not conn.execute(
                    "SELECT 1 FROM jobs WHERE phase IN ('fetch','analysis','abstracts') LIMIT 1"
                ).fetchone():
                    return
            thread = threading.Thread(target=self.work, args=(settings,), daemon=True)
            _threads[self.path] = thread
            thread.start()

    def work(self, settings: Settings):
        with closing(sqlite3.connect(str(self.path) + ".lock", timeout=0)) as lock:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError:
                return
            while True:
                with closing(self.connect()) as conn:
                    job = conn.execute(
                        "SELECT * FROM jobs WHERE phase IN ('fetch','analysis','abstracts') "
                        "ORDER BY due,id LIMIT 1"
                    ).fetchone()
                if not job:
                    for job_id in list(self._enrichers):
                        self._close_enricher(job_id)
                    # Serialize idle exit with start(): a new submit must always have a worker.
                    with _guard, closing(self.connect()) as conn:
                        if conn.execute(
                            "SELECT 1 FROM jobs WHERE phase IN ('fetch','analysis','abstracts')"
                        ).fetchone():
                            continue
                        # A new worker can start immediately after this guard
                        # is released. Hand back the process lock first.
                        lock.rollback()
                        if _threads.get(self.path) is threading.current_thread():
                            _threads.pop(self.path)
                    return
                delay = job["due"] - time.time()
                if delay > 0:
                    _wake.wait(min(delay, 60))
                    _wake.clear()
                    continue
                try:
                    self.step(dict(job), settings)
                except Exception:
                    LOG.exception("Search job %s interrupted", job["id"])
                    failures = job["failures"] + 1
                    self.update(
                        job["id"],
                        failures=failures,
                        due=time.time() + 30 * failures,
                        phase=f"attention:{job['phase']}" if failures >= 3 else job["phase"],
                        progress="已保留进度，可继续尝试"
                        if failures >= 3
                        else "连接中断，稍后自动继续",
                    )

    def _budget(self, job_id, *, reserve=False):
        with closing(self.connect()) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS request_usage "
                         "(job INTEGER PRIMARY KEY, used INTEGER NOT NULL)")
            if reserve:
                return bool(conn.execute(
                    "INSERT INTO request_usage VALUES(?,1) ON CONFLICT(job) DO UPDATE "
                    "SET used=used+1 WHERE used<?", (job_id, BATCH_REQUEST_LIMIT)
                ).rowcount)
            row = conn.execute("SELECT used FROM request_usage WHERE job=?", (job_id,)).fetchone()
            return not row or row[0] < BATCH_REQUEST_LIMIT

    def step(self, job, settings):
        request = json.loads(job["request"])
        if job["phase"] == "fetch":
            self.fetch(job, request)
            return
        run_id = job["run_id"]
        with self.db.connect() as conn:
            run = conn.execute(
                "SELECT started_at FROM sync_runs WHERE id=? AND profile_id=?",
                (run_id, job["profile"]),
            ).fetchone()
        if not run or run["started_at"] != request.get("origin", job["started"]):
            self._close_enricher(job["id"])
            self.update(job["id"], phase="done", progress="原检索记录已变更，后台任务已结束")
            return
        with limit_batch_requests(lambda: self._budget(job["id"], reserve=True)):
            if job["phase"] == "abstracts":
                self._recheck_abstract(job, settings)
            elif not self._budget(job["id"]):
                self._finish_analysis(job, "已达本批 AI 请求上限，剩余论文可按需处理")
            else:
                self._analyze(job, settings)

    def _finish_analysis(self, job, summary):
        state = json.loads(job["checkpoints"])
        if state.get("summary"):
            summary = state["summary"] + " · " + summary
        if state.get("partial"):
            summary += " · 部分来源返回不完整"
        with self.db.connect() as conn:
            missing = [row[0] for row in conn.execute(
                "SELECT p.id FROM paper_processing_status ps JOIN papers p ON p.id=ps.paper_id "
                "WHERE ps.sync_run_id=? AND length(trim(coalesce(p.abstract,'')))=0 "
                "AND NOT (ps.stage='complete' AND ps.status='classified') ORDER BY p.id",
                (job["run_id"],),
            )]
        if "targets" in state:
            targets = set(state["targets"])
            missing = [paper for paper in missing if paper in targets]
        if missing:
            self.update(
                job["id"], phase="abstracts", due=time.time()+86400,
                checkpoints=json.dumps({
                    "missing": missing, "partial": state.get("partial"),
                    "summary": state.get("summary", "摘要复查已结束"),
                }),
                progress=f"{summary} · {len(missing)} 篇次日再查公开摘要",
            )
        else:
            self.update(job["id"], phase="done", progress=summary)

    def _close_enricher(self, job_id):
        service = self._enrichers.pop(job_id, None)
        if close := getattr(service, "close", None):
            close()

    @staticmethod
    def _remaining_watch_lookups(conn, profile):
        conn.execute(
            "CREATE TABLE IF NOT EXISTS watch_lookups(day TEXT,profile TEXT,paper INTEGER,"
            "PRIMARY KEY(day,paper))"
        )
        used = conn.execute(
            "SELECT count(*) FROM watch_lookups WHERE day=? AND profile=?",
            (date.today().isoformat(), profile),
        ).fetchone()[0]
        return max(0, WATCH_ABSTRACT_LIMIT - used)

    def _watch_missing(self, job, request, run_id):
        """Rotate through this watch's own batch history, without attaching old hits to today."""
        from eduecon_radar.services.abstract_enrichment import is_non_research_front_matter

        profile, series = job["profile"], request["series"]
        with closing(self.connect()) as conn:
            # A retry of the original date range must not start extra work.
            if conn.execute(
                "SELECT 1 FROM jobs WHERE profile=? AND id<? "
                "AND json_extract(request,'$.series')=? "
                "AND json_extract(request,'$.until')=? LIMIT 1",
                (profile, job["id"], series, request["until"]),
            ).fetchone():
                return {}
            available = self._remaining_watch_lookups(conn, profile)
            if not available:
                return {}
            busy = set()
            for row in conn.execute(
                "SELECT checkpoints FROM jobs WHERE phase LIKE '%abstracts' "
                "OR phase LIKE '%analysis'"
            ):
                pending = json.loads(row["checkpoints"])
                busy.update(pending.get("missing", ()))
                busy.update(pending.get("targets", ()))
            conn.execute("ATTACH DATABASE ? AS library", (str(self.db.path.resolve()),))
            rows = conn.execute(
                """WITH watched AS (
                    SELECT j.run_id FROM jobs j JOIN library.sync_runs sr ON sr.id=j.run_id
                    WHERE j.profile=? AND sr.profile_id=j.profile AND sr.started_at=j.started
                      AND json_extract(j.request,'$.series')=?
                    UNION SELECT ?
                ), papers_in_scope AS (
                    SELECT ps.paper_id,MAX(ps.sync_run_id) rid, MIN(ps.sync_run_id) first_run
                    FROM watched w JOIN library.paper_processing_status ps
                      ON ps.sync_run_id=w.run_id
                    WHERE ps.human_decision='undecided' GROUP BY ps.paper_id
                )
                SELECT p.id,p.title,p.doi,json_extract(p.source_metadata_json,'$.DOI') source_doi,
                       ps.rid,ps.first_run,
                       json_extract(p.source_metadata_json,
                                    '$.abstract_enrichment.last_attempt_at') last_probe
                FROM papers_in_scope ps
                JOIN library.papers p ON p.id=ps.paper_id
                LEFT JOIN library.paper_profile_reviews r ON r.profile_id=? AND r.paper_id=p.id
                WHERE trim(coalesce(p.abstract,''))='' AND p.doi IS NOT NULL
                  AND coalesce(r.human_decision,'undecided')='undecided'
                  AND coalesce(json_extract(p.source_metadata_json,
                               '$.abstract_enrichment.status'),'')!='not_applicable'
                  AND (last_probe IS NULL OR julianday(last_probe)<=julianday('now') -
                       CASE WHEN json_extract(p.source_metadata_json,
                                    '$.abstract_enrichment.retryable') THEN 1 ELSE 7 END)
                ORDER BY last_probe,first_run,p.id""",
                (profile, series, run_id, profile),
            ).fetchall()
        fresh, backlog = [], []
        for row in rows:
            if (row["id"] in busy or not canonicalize_doi(row["doi"])
                    or source_doi_conflict(row["doi"], {"DOI": row["source_doi"]})
                    or is_non_research_front_matter(row["title"])):
                continue
            group = fresh if row["first_run"] == run_id else backlog
            group.append((str(row["id"]), row["rid"]))
        # Reserve two places for older omissions even when today's issue is large.
        return dict((fresh[:3] + backlog + fresh[3:])[:available])

    def _claim_watch_lookup(self, profile, paper_id):
        """Reserve before network I/O, including across interruptions and changed watches."""
        today = date.today().isoformat()
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if not self._remaining_watch_lookups(conn, profile):
                return False
            conn.execute("DELETE FROM watch_lookups WHERE day<?", (today,))
            return bool(conn.execute(
                "INSERT OR IGNORE INTO watch_lookups(day,profile,paper) VALUES(?,?,?)",
                (today, profile, paper_id),
            ).rowcount)

    def _lookup_abstract(self, job, settings, paper_id, *, watch=False):
        """Return the latest stored result. Never trust a stale provider snapshot."""
        from eduecon_radar.services.pipeline_builder import build_enrichment_service

        def current():
            with self.db.connect() as conn:
                return conn.execute(
                    "SELECT p.abstract, json_extract(p.source_metadata_json,"
                    "'$.abstract_enrichment') audit, ps.human_decision "
                    "FROM papers p JOIN paper_processing_status ps ON ps.paper_id=p.id "
                    "JOIN sync_runs sr ON ps.sync_run_id=sr.id AND sr.profile_id=? "
                    "WHERE p.id=? AND ps.sync_run_id=? AND NOT (ps.status='classified' "
                    "AND ps.stage='complete')", (job["profile"], paper_id, job["run_id"]),
                ).fetchone()

        row = current()
        if watch and row:
            # If the process stopped after the library commit but before the
            # checkpoint, replay the saved outcome, not the provider request.
            audit = json.loads(row["audit"] or "{}")
            if audit.get("run_key") == f"watch-{job['started']}":
                return row
            if row["abstract"] or str(audit.get("last_attempt_at") or "") >= job["started"]:
                return None
        if row and not (row["abstract"] or "").strip():
            if watch and (row["human_decision"] not in (None, "undecided")
                          or not self._claim_watch_lookup(job["profile"], paper_id)):
                return None
            if job["id"] not in self._enrichers:
                if watch:
                    from eduecon_radar.services.abstract_enrichment import AbstractEnrichmentService

                    service = AbstractEnrichmentService.for_watch(self.db, settings)
                    service.run_key = f"watch-{job['started']}"
                else:
                    service = build_enrichment_service(self.db, settings)
                self._enrichers[job["id"]] = service
            result = self._enrichers[job["id"]].enrich_papers(
                (paper_id,), workflow_batch_id=None, force_refresh=not watch
            )
            row = current()
            if watch and row and row["abstract"] and not result.enriched:
                return None  # A concurrent edit provided the abstract.
        return row

    def _after_lookup(self, job, settings, paper_id, row):
        request = json.loads(job["request"])
        with closing(self.connect()) as conn:
            available, _ = self._unclaimed_analysis(
                conn, job["profile"], job["run_id"], (paper_id,)
            )
        if (available and request.get("analyze") and settings.deepseek_api_key
                and row["human_decision"] in (None, "undecided") and self._budget(job["id"])
                and profile_store.needs_analysis(self.db, job["profile"], (paper_id,))):
            profile = load_profile_registry(
                settings.profiles_root, catalog_path=settings.journal_catalog_path,
            ).profile(job["profile"])
            services = build_local_pipeline_services(self.db, settings, profile=profile)
            try:
                result = process_batch(self.db, job["run_id"], (paper_id,), services)
                return bool(result["completed"])
            finally:
                if close := getattr(services.enrichment, "close", None):
                    close()
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE paper_processing_status SET status='abstract_ready', "
                "stage='abstract_translation', error_type=NULL,error_message=NULL, "
                "abstract_retrieval_json=?, updated_at=? WHERE sync_run_id=? AND paper_id=? "
                "AND NOT (status='classified' AND stage='complete')",
                (json.dumps({"status": "abstract_ready"}), datetime.now(UTC).isoformat(),
                 job["run_id"], paper_id),
            )
        return False

    def _recheck_abstract(self, job, settings):
        state = json.loads(job["checkpoints"])
        pending = state["missing"]
        watch = state.get("watch_runs")
        if not pending:
            self._close_enricher(job["id"])
            summary = state.get("summary", "摘要复查已结束")
            for key, label in (
                ("enriched", "补到公开摘要" if watch else "已补齐"), ("missing_count", "仍缺摘要"),
                ("pending_ai", "已补摘要，待分析"), ("failed_count", "来源暂不可用"),
            ):
                if state.get(key):
                    summary += f" · {label} {state[key]} 篇"
            if state.get("partial"):
                summary += " · 期刊检索未完整"
            self.update(job["id"], phase="done", progress=summary, checkpoints="{}")
            return

        # Persist delayed IDs separately so unavailable providers cannot block
        # untouched papers, even on pause/resume or after a process restart.
        delayed = state.setdefault("delayed", {})
        now = time.time()
        paper = next((p for p in pending if delayed.get(str(p), [0])[0] <= now), None)
        if paper is None:
            self._close_enricher(job["id"])
            due = min(delayed[str(p)][0] for p in pending)
            self.update(job["id"], due=due, progress=f"{len(pending)} 篇来源暂不可用，稍后再查")
            return
        self.update(job["id"], progress=f"正在复查公开摘要 · 剩余 {len(pending)} 篇")
        if watch:
            job = dict(job, run_id=watch[str(paper)])
        pending.remove(paper)
        _, attempts = delayed.pop(str(paper), (0, 0))
        retry = False
        due = time.time() + 60 * (attempts + 1)
        try:
            row = self._lookup_abstract(job, settings, paper, watch=bool(watch))
            if row and (row["abstract"] or "").strip():
                completed = self._after_lookup(job, settings, paper, row)
                key = "enriched" if completed or watch else "pending_ai"
                state[key] = state.get(key, 0) + 1
            elif row:
                audit = json.loads(row["audit"] or "{}")
                retry = bool(audit.get("retryable")) or audit.get("execution_state") == "pending"
                # Keep the workbench's per-run reason in step with this lookup,
                # without changing a title-only judgment or any human decision.
                lookup = dict(
                    status="needs_retry" if retry else "needs_manual_abstract",
                    retryable=retry, final_reason=audit.get("final_reason"),
                    attempts=audit.get("attempts", []), updated_at=audit.get("last_attempt_at"),
                )
                if audit.get("status") == "not_applicable":
                    lookup["status"] = "not_applicable"
                with self.db.connect() as conn:
                    conn.execute(
                        "UPDATE paper_processing_status SET abstract_retrieval_json=? "
                        "WHERE sync_run_id=? AND paper_id=? AND EXISTS "
                        "(SELECT 1 FROM papers WHERE id=? AND coalesce(abstract,'')='')",
                        (json.dumps(lookup, ensure_ascii=False), job["run_id"], paper, paper),
                    )
                if retry:
                    for item in audit.get("attempts", []):
                        when = parse_datetime(item.get("next_retry_at"))
                        if item.get("retryable") and when:
                            due = max(due, when.timestamp())
                elif audit.get("status") != "not_applicable":
                    failed = audit.get("failed_sources") or audit.get("final_reason") in {
                        "provider_access_denied", "provider_response_parse_error"
                    }
                    key = "failed_count" if failed else "missing_count"
                    state[key] = state.get(key, 0) + 1
        except Exception:
            LOG.exception("Abstract follow-up interrupted for paper %s", paper)
            retry = True
        if retry:
            if not watch and attempts < 2:
                pending.append(paper)
                delayed[str(paper)] = (due, attempts + 1)
            else:
                state["failed_count"] = state.get("failed_count", 0) + 1
        self.checkpoint(job["id"], "abstracts", state)
        waiting = pending and len(delayed) == len(pending)
        if waiting or not pending:
            self._close_enricher(job["id"])
        self.update(
            job["id"], failures=0,
            due=min(v[0] for v in delayed.values()) if waiting else time.time(),
            progress=f"{len(pending)} 篇来源暂不可用，稍后再查" if waiting
            else f"正在复查公开摘要 · 剩余 {len(pending)} 篇",
        )

    def _requested_action(self, job, settings, action, targets):
        run_id = job["run_id"]
        paper_id = targets[0] if targets else None
        if action != "titles" and not self._action_paper(job["profile"], run_id, paper_id):
            self.update(job["id"], phase="done", progress="论文已移除或来源待核对，已停止处理")
            return
        profile = load_profile_registry(
            settings.profiles_root, catalog_path=settings.journal_catalog_path,
        ).profile(job["profile"])
        services = build_local_pipeline_services(self.db, settings, profile=profile)
        try:
            if action == "titles":
                with self.db.connect() as conn:
                    rows = conn.execute(
                        f"""SELECT p.id,p.doi,json_extract(p.source_metadata_json,'$.DOI') raw_doi
                        FROM paper_processing_status ps JOIN papers p ON ps.paper_id=p.id
                        LEFT JOIN paper_translations pt ON p.id=pt.paper_id
                        WHERE ps.sync_run_id=? AND trim(coalesce({usable_translation_sql('title')},
                        ''))='' ORDER BY p.id""", (run_id,)
                    )
                    ids = tuple(row["id"] for row in rows if not source_doi_conflict(
                        row["doi"], {"DOI": row["raw_doi"]}
                    ))
                message = "本批没有需要补译的标题"
                if ids:
                    result = translate_titles_for_paper_ids(self.db, run_id, ids, services)
                    message = (f"补译标题 {result['translated']} 篇 · "
                               f"仍待补译 {result['pending'] + result['failed']} 篇")
            elif action == "translate":
                outcome = retranslate_abstract(self.db, run_id, paper_id, services)
                message = "已更新中文摘要" if outcome["translated"] else "未改动现有译文"
            elif action == "rescreen":
                outcome = rescreen_paper(self.db, run_id, paper_id, services)
                message = ("已更新本方向的 AI 建议" if outcome["status"] == "classified"
                           else "未取得新建议，可稍后重试")
            else:
                translate_titles_for_paper_ids(self.db, run_id, (paper_id,), services)
                result = process_batch(
                    self.db, run_id, (paper_id,), services, force_abstract_refresh=True,
                )
                if result["needs_retry"]:
                    message = "部分步骤未完成，可稍后重试"
                elif result["needs_abstract"]:
                    message = "暂未取得摘要，可稍后再查或手动补充"
                else:
                    message = "已整理这篇论文"
        finally:
            if close := getattr(services.enrichment, "close", None):
                close()
        # The one in-flight operation has finished even if Pause was clicked
        # during it. Do not issue the paid request again on Resume.
        with closing(self.connect()) as conn, conn:
            conn.execute("UPDATE jobs SET phase='done',progress=? WHERE id=?", (message, job["id"]))

    def _analyze(self, job, settings):
        run_id = job["run_id"]
        if not settings.deepseek_api_key:
            self.update(
                job["id"], phase=f"attention:{job['phase']}", progress="配置 AI 后可继续分析"
            )
            return
        state = json.loads(job["checkpoints"])
        if action := json.loads(job["request"]).get("action"):
            self._requested_action(job, settings, action, state["targets"])
            return
        targets = json.dumps(state["targets"]) if "targets" in state else None
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT paper_id,status,attempts FROM paper_processing_status "
                "WHERE sync_run_id=? AND human_decision='undecided' "
                "AND (? IS NULL OR paper_id IN (SELECT value FROM json_each(?))) ORDER BY paper_id",
                (run_id, targets, targets),
            ).fetchall()
        unfinished = [r for r in rows if r["status"] in RESUMABLE_PROCESSING_STATUSES]
        baseline = state.get("baseline", {})
        attempts = {r["paper_id"]: r["attempts"] for r in unfinished}
        spent = {pid: n - baseline.get(str(pid), 0) for pid, n in attempts.items()}
        fresh = [pid for pid, n in spent.items() if n == 0]
        retry = [
            r["paper_id"]
            for r in unfinished
            if spent[r["paper_id"]] < 2
            or r["status"] in {"processing", "abstract_ready", "classification_ready"}
        ]
        batch = (fresh or retry)[:10]
        if batch:
            # Eligibility may have changed during a pause or in a different run.
            eligible = profile_store.needs_analysis(self.db, job["profile"], tuple(batch))
            skip = set(batch).difference(eligible)
            if skip:
                state["targets"] = [r["paper_id"] for r in rows if r["paper_id"] not in skip]
                self.checkpoint(job["id"], "analysis", state)
                return
            self.update(
                job["id"],
                progress=f"正在整理文献 · 已处理 {len(rows) - len(unfinished)}/{len(rows)} 篇",
            )
            if not fresh and not state.get("retry_started"):
                self.update(
                    job["id"],
                    due=time.time() + 30,
                    checkpoints=json.dumps(dict(state, retry_started=True)),
                    progress="部分请求暂时失败，稍后自动重试",
                )
                return
            profile = load_profile_registry(
                settings.profiles_root,
                catalog_path=settings.journal_catalog_path,
            ).profile(job["profile"])
            services = build_local_pipeline_services(self.db, settings, profile=profile)
            translate_titles_for_paper_ids(self.db, run_id, tuple(batch), services)
            for paper_id in batch:
                if self.paused(job["id"]) or not self._budget(job["id"]):
                    break
                try:
                    process_batch(self.db, run_id, (paper_id,), services)
                except Exception:
                    LOG.exception("Paper %s needs another attempt", paper_id)
                    with self.db.connect() as conn:
                        conn.execute(
                            "UPDATE paper_processing_status SET status='needs_retry', "
                            "attempts=max(attempts,?) "
                            "WHERE sync_run_id=? AND paper_id=?",
                            (attempts[paper_id] + 1, run_id, paper_id),
                        )
            if close := getattr(services.enrichment, "close", None):
                close()
            self.update(job["id"], failures=0, due=time.time())
            return
        summary = f"本次整理 {len(rows)} 篇，可逐篇审核"
        if unfinished:
            summary += f" · {len(unfinished)} 篇分析仍待重试"
        self._finish_analysis(job, summary)

    def _watch_candidates(self, run_id, profile_id):
        """Ignore overlap rediscoveries, including older articles never sent to AI.

        A newly deposited abstract can upgrade a previous title-only judgment.
        """
        with self.db.connect() as conn:
            rows = conn.execute(
                """SELECT ps.paper_id, EXISTS(
                       SELECT 1 FROM paper_processing_status prior
                       JOIN sync_runs old ON prior.sync_run_id=old.id
                       WHERE prior.paper_id=ps.paper_id AND prior.sync_run_id<?
                       AND old.profile_id=?) seen,
                   (pa.screening_basis='title_only' AND length(trim(coalesce(p.abstract,'')))>0
                    AND EXISTS (SELECT 1 FROM paper_metadata_provenance mp
                      WHERE mp.paper_id=ps.paper_id AND mp.field_name='abstract'
                      AND mp.is_current=1 AND mp.source_name='crossref'
                      AND mp.fetched_at>=sr.started_at)) upgrade
                   FROM paper_processing_status ps JOIN sync_runs sr ON sr.id=ps.sync_run_id
                   JOIN papers p ON p.id=ps.paper_id
                   LEFT JOIN paper_profile_assessments pa ON pa.paper_id=ps.paper_id
                   AND pa.profile_id=sr.profile_id WHERE ps.sync_run_id=? ORDER BY ps.paper_id""",
                (run_id, profile_id, run_id),
            ).fetchall()
        new = tuple(r["paper_id"] for r in rows if not r["seen"])
        return new, tuple(r["paper_id"] for r in rows if r["seen"] and r["upgrade"])

    def fetch(self, job, request):
        journals = tuple(RegistryJournal(**j) for j in request["journals"])
        since, until = date.fromisoformat(request["since"]), date.fromisoformat(request["until"])
        checkpoints = json.loads(job["checkpoints"])
        client = CrossrefClient()
        sync = JournalSyncService(self.db, client, profile_id=job["profile"])
        try:
            for journal in journals:
                if self.paused(job["id"]):
                    return
                previous = checkpoints.get(journal.journal_key)
                if previous and (not previous.get("query_errors") or previous.get("_retried")):
                    continue
                self.update(job["id"], progress=f"正在检索 {journal.canonical_name}")
                (result,) = sync.collect(
                    (journal,), since=since, until=until, per_journal_limit=None
                )
                if previous:
                    result = _combine_attempts(JournalSyncResult(**previous), result)
                checkpoints[journal.journal_key] = asdict(result)
                if previous:
                    checkpoints[journal.journal_key]["_retried"] = True
                # Persist the partial page and provider deadline together, even
                # if the user pressed Pause while the request was in flight.
                if client.retry_at > time.time() and (
                    len(checkpoints) < len(journals)
                    or any(r["query_errors"] and not r.get("_retried")
                           for r in checkpoints.values())
                ):
                    self.checkpoint(job["id"], "fetch", checkpoints, retry_at=client.retry_at)
                    return
                self.checkpoint(job["id"], "fetch", checkpoints)
        finally:
            client.client.close()
        if any(row["query_errors"] and not row.get("_retried") for row in checkpoints.values()):
            self.update(
                job["id"], due=time.time() + 30, progress="已保留找到的论文，稍后重查异常期刊"
            )
            return
        for row in checkpoints.values():
            row.pop("_retried", None)
        results = [JournalSyncResult(**row) for row in checkpoints.values()]
        run_id = sync.record(journals, since, until, None, results, started_at=job["started"])
        ids = ensure_paper_statuses(self.db, run_id)
        partial = any(r.query_errors for r in results)
        progress = f"已获取 {len(ids)} 篇"
        if request.get("series"):
            new, upgraded = self._watch_candidates(run_id, job["profile"])
            ids = new + upgraded
            progress = f"本方向新收 {len(new)} 篇"
            if upgraded:
                progress += f" · {len(upgraded)} 篇补上摘要"
        targets = (
            profile_store.needs_analysis(self.db, job["profile"], tuple(ids))
            if request["analyze"] and ids else ()
        )
        watch_summary = progress if request.get("series") else None
        if partial:
            progress = ("部分来源返回不完整 · " + progress if ids
                        else "本次检索未完整，已保留此前进度")
        probes = {}
        if request.get("series") and not request["analyze"] and not partial:
            probes = self._watch_missing(job, request, run_id)
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if targets:
                targets, _ = self._unclaimed_analysis(conn, job["profile"], run_id, targets)
            state = {"targets": targets, "partial": partial} if targets else {}
            if watch_summary and targets:
                state["summary"] = watch_summary
            phase = "analysis" if targets else "done"
            if probes:
                state = {
                    "missing": list(map(int, probes)), "watch_runs": probes, "summary": progress
                }
                phase = "abstracts"
                progress += f" · 后台补查 {len(probes)} 篇公开摘要"
            conn.execute(
                "UPDATE jobs SET run_id=?, checkpoints=?, failures=0, phase=?, progress=? "
                "WHERE id=? AND phase='fetch'",
                (run_id, json.dumps(state), phase, progress, job["id"]),
            )
