from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from eduecon_radar.schemas import JournalConfig, PaperMetadata
from eduecon_radar.services.deduplication import fingerprint_paper, normalize_doi, normalize_title
from eduecon_radar.services.doi import source_doi_conflict
from eduecon_radar.services.metadata_provenance import (
    PROVENANCE_FIELDS,
    deep_merge_metadata,
    load_source_priorities,
    merge_field,
    provenance_schema_ready,
    record_provenance,
    source_identity,
    value_is_empty,
)

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS journals (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL, short_name TEXT NOT NULL UNIQUE,
 issn TEXT NOT NULL, eissn TEXT, rank INTEGER, rank_source TEXT, priority TEXT NOT NULL,
 enabled INTEGER NOT NULL DEFAULT 1, last_synced_at TEXT, created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
 id INTEGER PRIMARY KEY, doi TEXT UNIQUE, fingerprint TEXT NOT NULL UNIQUE,
 title TEXT NOT NULL, abstract TEXT, authors_json TEXT NOT NULL DEFAULT '[]',
 journal_id INTEGER NOT NULL REFERENCES journals(id), publisher TEXT, article_type TEXT,
 online_date TEXT, issue_date TEXT, volume TEXT, issue TEXT, pages TEXT, source_url TEXT,
 open_access_url TEXT, keywords_json TEXT NOT NULL DEFAULT '[]',
 jel_codes_json TEXT NOT NULL DEFAULT '[]', source_metadata_json TEXT NOT NULL DEFAULT '{}',
 first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, created_at TEXT NOT NULL,
 updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS screenings (
 id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
 rule_score REAL NOT NULL DEFAULT 0, rule_hits_json TEXT NOT NULL DEFAULT '{}',
 ai_decision TEXT NOT NULL DEFAULT 'unprocessed', ai_confidence REAL, ai_reason TEXT,
 topics_json TEXT NOT NULL DEFAULT '[]', education_level TEXT, country_or_region TEXT,
 method TEXT, research_question TEXT, data_and_sample TEXT, identification_strategy TEXT,
 main_result TEXT, heterogeneity TEXT, policy_implication TEXT, chinese_title TEXT,
 chinese_summary TEXT, missing_information_json TEXT NOT NULL DEFAULT '[]',
 model_name TEXT NOT NULL, prompt_version TEXT NOT NULL, screened_at TEXT NOT NULL,
 UNIQUE(paper_id, model_name, prompt_version)
);
CREATE TABLE IF NOT EXISTS reviews (
 id INTEGER PRIMARY KEY, paper_id INTEGER NOT NULL UNIQUE REFERENCES papers(id) ON DELETE CASCADE,
 status TEXT NOT NULL DEFAULT 'pending', reviewer_note TEXT, edited_chinese_title TEXT,
 edited_chinese_summary TEXT, verified_numbers INTEGER NOT NULL DEFAULT 0,
 verified_causal_language INTEGER NOT NULL DEFAULT 0, reviewed_at TEXT
);
CREATE TABLE IF NOT EXISTS sync_runs (
 id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
 journals_checked INTEGER NOT NULL DEFAULT 0, records_fetched INTEGER NOT NULL DEFAULT 0,
 records_inserted INTEGER NOT NULL DEFAULT 0, records_updated INTEGER NOT NULL DEFAULT 0,
 records_failed INTEGER NOT NULL DEFAULT 0, ai_calls INTEGER NOT NULL DEFAULT 0,
 input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
 estimated_cost REAL NOT NULL DEFAULT 0, error_summary TEXT
);
CREATE INDEX IF NOT EXISTS idx_papers_journal ON papers(journal_id);
CREATE INDEX IF NOT EXISTS idx_screenings_decision ON screenings(ai_decision);
CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


def paper_fingerprint(paper: PaperMetadata, journal_id: int) -> str:
    issued = paper.issue_date or paper.online_date
    return fingerprint_paper(
        paper.title, paper.authors[0] if paper.authors else "",
        issued.year if issued else None, str(journal_id),
    )


def find_paper(
    connection: sqlite3.Connection, paper: PaperMetadata, journal_id: int
) -> sqlite3.Row | None:
    """An exact DOI wins. Only use bibliographic fallback if one DOI is missing."""
    doi = normalize_doi(paper.doi)
    if doi:
        match = connection.execute("SELECT * FROM papers WHERE doi=?", (doi,)).fetchone()
        if match:
            return match
    fingerprint = paper_fingerprint(paper, journal_id)
    if doi:
        match = connection.execute(
            "SELECT * FROM papers WHERE fingerprint=? AND doi IS NULL", (fingerprint,)
        ).fetchone()
        if match:
            return match
    else:
        # Same-year editorials can have the same bibliographic fingerprint and
        # several distinct DOIs. An observation without a DOI cannot choose one.
        matches = connection.execute(
            "SELECT * FROM papers WHERE fingerprint=? OR fingerprint GLOB ? LIMIT 2",
            (fingerprint, fingerprint + ":*"),
        ).fetchall()
        if len(matches) > 1:
            raise ValueError("缺少 DOI，同名论文无法唯一识别")
        if matches:
            return matches[0]

    # Online-first to issue assignment may move a paper across calendar years.
    # Require an author and an unambiguous match. Almost all incoming items
    # have a DOI, so keep the fallback confined to the small no-DOI subset.
    author = normalize_title(paper.authors[0]) if paper.authors else ""
    if not author:
        return None
    title = normalize_title(paper.title)
    candidates = connection.execute(
        "SELECT id,title,authors_json,issue_date FROM papers WHERE journal_id=?"
        + (" AND doi IS NULL" if doi else ""),
        (journal_id,),
    )
    match_id = None
    for candidate in candidates:
        if normalize_title(candidate["title"]) != title:
            continue
        authors = json.loads(candidate["authors_json"])
        if not authors or normalize_title(authors[0]) != author:
            continue
        if paper.issue_date and candidate["issue_date"]:
            continue
        if match_id is not None:
            raise ValueError("同名论文的在线发表记录无法唯一识别")
        match_id = candidate["id"]
    if match_id is None:
        return None
    return connection.execute("SELECT * FROM papers WHERE id=?", (match_id,)).fetchone()


def _unique_fingerprint(
    connection: sqlite3.Connection, fingerprint: str, doi: str | None, paper_id: int = 0
) -> str:
    # Legacy databases require a unique fingerprint. Retain both legitimate
    # records without changing the schema or changing their IDs on rediscovery.
    if doi and connection.execute(
        "SELECT 1 FROM papers WHERE fingerprint=? AND id<>?", (fingerprint, paper_id)
    ).fetchone():
        return f"{fingerprint}:{doi}"
    return fingerprint


def tombstone_matches(
    connection: sqlite3.Connection, doi: str | None, fingerprint: str
) -> bool:
    restored = any(
        row[1] == "restored_at" for row in connection.execute("PRAGMA table_info(paper_tombstones)")
    )
    return connection.execute(
        """SELECT 1 FROM paper_tombstones
        WHERE (doi=? OR ((? IS NULL OR doi IS NULL) AND
               (fingerprint=? OR fingerprint GLOB ?)))"""
        + (" AND restored_at IS NULL" if restored else "") + " LIMIT 1",
        (doi, doi, fingerprint, fingerprint + ":*"),
    ).fetchone() is not None


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def init_schema(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def upsert_journal(self, journal: JournalConfig) -> int:
        now = utcnow()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO journals
                (name,short_name,issn,eissn,rank,rank_source,priority,enabled,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(short_name) DO UPDATE SET name=excluded.name,issn=excluded.issn,
                eissn=excluded.eissn,rank=excluded.rank,rank_source=excluded.rank_source,
                priority=excluded.priority,enabled=excluded.enabled,updated_at=excluded.updated_at""",
                (
                    journal.name,
                    journal.short_name,
                    journal.issn,
                    journal.eissn,
                    journal.rank,
                    journal.rank_source,
                    journal.priority,
                    int(journal.enabled),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT id FROM journals WHERE short_name=?", (journal.short_name,)
            ).fetchone()
            assert row is not None
            return int(row["id"])

    def upsert_paper(self, paper: PaperMetadata, journal_id: int) -> tuple[int, bool]:
        stored = self.store_paper(paper, journal_id)
        assert stored is not None
        return stored[0], stored[1] == "inserted"

    def store_paper(
        self, paper: PaperMetadata, journal_id: int, *, respect_removals: bool = False
    ) -> tuple[int, str] | None:
        """Resolve identity, apply updates and report the result in one transaction."""
        now = utcnow()
        doi = normalize_doi(paper.doi)
        raw_doi = normalize_doi(paper.source_metadata.get("DOI"))
        if raw_doi and doi and raw_doi != doi:
            raise ValueError("题录 DOI 与来源 DOI 不一致")
        if raw_doi and not doi:
            doi = raw_doi
            paper = paper.model_copy(update={"doi": doi})
        fingerprint = paper_fingerprint(paper, journal_id)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            archives = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paper_tombstones'"
            ).fetchone()
            if archives and respect_removals and tombstone_matches(connection, doi, fingerprint):
                return None
            existing = find_paper(connection, paper, journal_id)
            if existing is None:
                fingerprint = _unique_fingerprint(connection, fingerprint, doi)
            values = (
                doi,
                fingerprint,
                paper.title,
                paper.abstract,
                json.dumps(paper.authors, ensure_ascii=False),
                journal_id,
                paper.publisher,
                paper.article_type,
                paper.online_date.isoformat() if paper.online_date else None,
                paper.issue_date.isoformat() if paper.issue_date else None,
                paper.volume,
                paper.issue,
                paper.pages,
                paper.source_url,
                paper.open_access_url,
                json.dumps(paper.keywords, ensure_ascii=False),
                json.dumps(paper.jel_codes, ensure_ascii=False),
                json.dumps(paper.source_metadata, ensure_ascii=False),
            )
            if existing:
                paper_id = int(existing["id"])
                existing_metadata = json.loads(existing["source_metadata_json"] or "{}")
                if source_doi_conflict(existing["doi"], existing_metadata):
                    # An older importer sometimes merged same-title records.
                    # Never silently "fix" their links, sources or translations
                    # until the two source records have been reconciled.
                    return paper_id, "conflict"
                _, priorities = load_source_priorities()
                source_name, source_record_id = source_identity(paper.source_metadata)
                incoming_priority = priorities.get(source_name, 0)
                incoming = {
                    "doi": values[0],
                    "title": values[2],
                    "abstract": values[3],
                    "authors_json": values[4],
                    "publisher": values[6],
                    "article_type": values[7],
                    "online_date": values[8],
                    "issue_date": values[9],
                    "volume": values[10],
                    "issue": values[11],
                    "pages": values[12],
                    "source_url": values[13],
                    "open_access_url": values[14],
                    "keywords_json": values[15],
                    "jel_codes_json": values[16],
                }
                has_provenance = provenance_schema_ready(connection)
                decisions = {}
                merged = {}
                priorities_by_field = dict(connection.execute(
                    "SELECT field_name,source_priority FROM paper_metadata_provenance "
                    "WHERE paper_id=? AND is_current=1 ORDER BY id", (paper_id,)
                )) if has_provenance else {}
                if existing_metadata.get("abstract_source") == "manual":
                    priorities_by_field["abstract"] = priorities["manual"]
                for field_name in PROVENANCE_FIELDS:
                    decision = merge_field(
                        field_name,
                        existing[field_name],
                        incoming[field_name],
                        current_priority=priorities_by_field.get(field_name, 0),
                        incoming_priority=incoming_priority,
                    )
                    decisions[field_name] = decision
                    merged[field_name] = decision.value
                merged_metadata = deep_merge_metadata(
                    existing_metadata, paper.source_metadata
                )
                title_changed = merged["title"] != existing["title"]
                abstract_changed = merged["abstract"] != existing["abstract"]
                translation_table = connection.execute(
                    "SELECT 1 FROM sqlite_master "
                    "WHERE type='table' AND name='paper_translations'"
                ).fetchone()
                if translation_table and (title_changed or abstract_changed):
                    translation = connection.execute(
                        "SELECT title_translation_source,abstract_translation_source "
                        "FROM paper_translations WHERE paper_id=?",
                        (paper_id,),
                    ).fetchone()
                    if translation and title_changed and (
                        translation["title_translation_source"] != "human_edited"
                    ):
                        connection.execute(
                            "UPDATE paper_translations SET chinese_title=NULL,"
                            "title_translation_status='pending',"
                            "title_translation_source=NULL,updated_at=? WHERE paper_id=?",
                            (now, paper_id),
                        )
                        provenance = merged_metadata.get(
                            "title_translation_provenance"
                        )
                        provenance = (
                            dict(provenance) if isinstance(provenance, dict) else {}
                        )
                        provenance.update(status="stale", stale_at=now)
                        merged_metadata["title_translation_provenance"] = provenance
                    if translation and abstract_changed and (
                        translation["abstract_translation_source"] != "human_edited"
                    ):
                        connection.execute(
                            "UPDATE paper_translations SET chinese_abstract=NULL,"
                            "abstract_translation_status='pending',"
                            "abstract_translation_source=NULL,updated_at=? WHERE paper_id=?",
                            (now, paper_id),
                        )
                        provenance = merged_metadata.get(
                            "abstract_translation_provenance"
                        )
                        provenance = (
                            dict(provenance) if isinstance(provenance, dict) else {}
                        )
                        provenance.update(status="stale", stale_at=now)
                        merged_metadata["abstract_translation_provenance"] = provenance
                merged["source_metadata_json"] = json.dumps(
                    merged_metadata, ensure_ascii=False
                )
                merged_year = merged["issue_date"] or merged["online_date"]
                merged_year_value = int(str(merged_year)[:4]) if merged_year else None
                merged_authors = json.loads(merged["authors_json"] or "[]")
                merged_fingerprint = fingerprint_paper(
                    merged["title"],
                    merged_authors[0] if merged_authors else "",
                    merged_year_value,
                    str(journal_id),
                )
                merged_fingerprint = _unique_fingerprint(
                    connection, merged_fingerprint, merged["doi"], paper_id
                )
                content_changed = (
                    merged_fingerprint != existing["fingerprint"]
                    or journal_id != existing["journal_id"]
                    or any(
                        merged[field_name] != existing[field_name]
                        for field_name in PROVENANCE_FIELDS
                    )
                    or merged["source_metadata_json"] != existing["source_metadata_json"]
                )
                if content_changed:
                    connection.execute(
                        """UPDATE papers SET doi=?,fingerprint=?,title=?,abstract=?,
                        authors_json=?,journal_id=?,publisher=?,article_type=?,online_date=?,
                        issue_date=?,volume=?,issue=?,pages=?,source_url=?,open_access_url=?,
                        keywords_json=?,jel_codes_json=?,source_metadata_json=?,last_seen_at=?,
                        updated_at=? WHERE id=?""",
                        (
                            merged["doi"],
                            merged_fingerprint,
                            merged["title"],
                            merged["abstract"],
                            merged["authors_json"],
                            journal_id,
                            merged["publisher"],
                            merged["article_type"],
                            merged["online_date"],
                            merged["issue_date"],
                            merged["volume"],
                            merged["issue"],
                            merged["pages"],
                            merged["source_url"],
                            merged["open_access_url"],
                            merged["keywords_json"],
                            merged["jel_codes_json"],
                            merged["source_metadata_json"],
                            now,
                            now,
                            paper_id,
                        ),
                    )
                else:
                    connection.execute(
                        "UPDATE papers SET last_seen_at=? WHERE id=?", (now, paper_id)
                    )
                if has_provenance:
                    for field_name, decision in decisions.items():
                        if decision.decision is None:
                            continue
                        record_provenance(
                            connection,
                            paper_id=paper_id,
                            field_name=field_name,
                            value=decision.value,
                            source_name=source_name,
                            source_record_id=source_record_id,
                            source_priority=incoming_priority,
                            decision=decision.decision,
                            reason=decision.reason,
                            quality_flags=decision.quality_flags,
                            is_current=decision.changed,
                        )
                return paper_id, "updated" if content_changed else "unchanged"
            # Legacy tables use INTEGER PRIMARY KEY and may recycle a removed
            # ID. Sync histories keep numeric IDs even after removal. The
            # archive retains each original ID, including restored tombstones.
            next_id = None
            if archives:
                next_id = connection.execute(
                    """SELECT 1 + max(
                         coalesce((SELECT max(id) FROM papers), 0),
                         coalesce(max(json_extract(archived_json, '$.paper.id')), 0)
                    ) FROM paper_tombstones"""
                ).fetchone()[0]
            cursor = connection.execute(
                """INSERT INTO papers
                (id,doi,fingerprint,title,abstract,authors_json,journal_id,publisher,article_type,
                online_date,issue_date,volume,issue,pages,source_url,open_access_url,keywords_json,
                jel_codes_json,source_metadata_json,first_seen_at,last_seen_at,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (next_id, *values, now, now, now, now),
            )
            paper_id = int(cursor.lastrowid)
            connection.execute(
                "INSERT INTO reviews (paper_id,status) VALUES (?,'pending')", (paper_id,)
            )
            if provenance_schema_ready(connection):
                _, priorities = load_source_priorities()
                source_name, source_record_id = source_identity(paper.source_metadata)
                priority = priorities.get(source_name, 0)
                for field_name, value in zip(
                    PROVENANCE_FIELDS,
                    (
                        doi,
                        paper.title,
                        paper.abstract,
                        json.dumps(paper.authors, ensure_ascii=False),
                        paper.publisher,
                        paper.article_type,
                        paper.online_date.isoformat() if paper.online_date else None,
                        paper.issue_date.isoformat() if paper.issue_date else None,
                        paper.volume,
                        paper.issue,
                        paper.pages,
                        paper.source_url,
                        paper.open_access_url,
                        json.dumps(paper.keywords, ensure_ascii=False),
                        json.dumps(paper.jel_codes, ensure_ascii=False),
                    ),
                    strict=True,
                ):
                    # ``_empty`` (not a bare ``is not None``) because an empty
                    # JSON container — "[]" keywords, "[]" JEL codes — is the
                    # absence of a fact.  Recording it as an accepted value made
                    # the provenance table claim a source had supplied "no JEL
                    # codes", which is not something any source asserted.
                    if not value_is_empty(value):
                        record_provenance(
                            connection,
                            paper_id=paper_id,
                            field_name=field_name,
                            value=value,
                            source_name=source_name,
                            source_record_id=source_record_id,
                            source_priority=priority,
                            decision="accepted",
                            reason="initial_insert",
                            is_current=True,
                        )
            return paper_id, "inserted"

    def start_sync_run(self) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO sync_runs (started_at,status) VALUES (?,'running')", (utcnow(),)
            )
            return int(cursor.lastrowid)

    def finish_sync_run(
        self, run_id: int, *, status: str, stats: dict, error: str | None = None
    ) -> None:
        allowed = {
            "journals_checked",
            "records_fetched",
            "records_inserted",
            "records_updated",
            "records_failed",
            "ai_calls",
            "input_tokens",
            "output_tokens",
            "estimated_cost",
        }
        fields = {key: value for key, value in stats.items() if key in allowed}
        assignments = [f"{key}=?" for key in fields]
        values = list(fields.values())
        assignments.extend(["finished_at=?", "status=?", "error_summary=?"])
        values.extend([utcnow(), status, error, run_id])
        with self.connect() as connection:
            connection.execute(
                f"UPDATE sync_runs SET {','.join(assignments)} WHERE id=?",
                values,  # noqa: S608
            )
