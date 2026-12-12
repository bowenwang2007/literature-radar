"""Recover verified legacy, authorless issue notices from a mixed DOI import.

Close the app. First use --database FILE --evidence LOCAL.json --fetch for a
read-only check (sends only DOI identifiers to Crossref). Keep this file private.
Inspect the results, then repeat without --fetch and add --apply --backup COPY.
COPY must be an independent, byte-for-byte copy of the closed database.

No new papers or assignments are created. A change requires both a public
Crossref observation and the original source ledger's field hashes. The
database keeps every historical observation, including conflicting ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from eduecon_radar.services.crossref import (
    CROSSREF_SELECT_FIELDS,
    CrossrefClient,
    parse_crossref_item,
)
from eduecon_radar.services.deduplication import fingerprint_paper
from eduecon_radar.services.doi import canonicalize_doi, source_doi_conflict
from eduecon_radar.services.metadata_provenance import value_sha256

FIELDS = ("volume", "issue", "pages", "issue_date", "online_date", "source_url")
PUBLIC = set(CROSSREF_SELECT_FIELDS.split(","))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def conflicts(conn):
    for paper in conn.execute(
        """SELECT p.*, j.issn, j.eissn FROM papers p JOIN journals j ON j.id=p.journal_id
           WHERE p.doi IS NOT NULL AND json_extract(p.source_metadata_json,'$.DOI') IS NOT NULL"""
    ):
        metadata = json.loads(paper["source_metadata_json"])
        if source_doi_conflict(paper["doi"], metadata):
            ledger = conn.execute(
                "SELECT * FROM paper_metadata_provenance WHERE paper_id=? ORDER BY id",
                (paper["id"],),
            ).fetchall()
            yield paper, metadata, ledger


def identifiers(ledger):
    return {
        doi for event in ledger if event["source_name"] == "crossref"
        if (doi := canonicalize_doi(event["source_record_id"]))
    }


def fetch_evidence(cases, path):
    require(not path.exists(), "Evidence file already exists")
    dois = {doi for _, _, ledger in cases for doi in identifiers(ledger)}
    require(0 < len(dois) <= 32, "Expected a small set of public identifiers")
    records = {}
    client = CrossrefClient()
    with closing(client.client):
        for doi in sorted(dois):
            message = client.fetch_work(doi)
            require(message and canonicalize_doi(message.get("DOI")) == doi, "Lookup mismatch")
            records[doi] = {k: v for k, v in message.items() if k in PUBLIC}
            time.sleep(0.3)
    with path.open("x", encoding="utf-8") as out:
        json.dump({"checked_at": datetime.now(UTC).isoformat(), "records": records}, out,
                  ensure_ascii=False, indent=2)


def verify(paper, metadata, ledger, records):
    """Return only the public fields and the ledger IDs to reactivate."""
    primary = canonicalize_doi(paper["doi"])
    secondary = canonicalize_doi(metadata["DOI"])
    dois = identifiers(ledger)
    require(primary and secondary and {primary, secondary} <= dois, "Missing DOI provenance")
    require(not paper["abstract"] and not json.loads(paper["authors_json"])
            and not metadata.get("abstract_source"), "Has authors or abstract data")
    require(metadata.get("abstract_enrichment", {}).get("normalized_doi", primary) == primary,
            "Different abstract identity")
    require(any(e["decision"] == "conflict" and e["field_name"] == "doi" for e in ledger),
            "No recorded DOI conflict")
    held = {paper["issn"], paper["eissn"]} - {None, ""}
    editions = set()
    for doi in dois:
        item = records[doi]
        require(canonicalize_doi(item["DOI"]) == doi and item["URL"] == f"https://doi.org/{doi}",
                "Source identity mismatch")
        require(held.intersection(item["ISSN"]), "Journal mismatch")
        require(item["title"] == [paper["title"]] and not item.get("author")
                and not item.get("abstract"), "Not an identical authorless heading")
        editions.add((item.get("volume"), item.get("issue"), str(item.get("published-print"))))
    require(len(editions) == len(dois), "Issue identities ambiguous")
    require(paper["source_url"] == records[secondary]["URL"] and all(
        metadata[k] == records[secondary].get(k) for k in PUBLIC.intersection(metadata)
    ), "Stored provider record changed")

    raw = {k: v for k, v in records[primary].items() if k in PUBLIC}
    original = parse_crossref_item(raw)
    require(original.issue_date is not None and fingerprint_paper(
        original.title, "", original.issue_date.year, str(paper["journal_id"])
    ) == paper["fingerprint"], "Fingerprint would change")
    values = original.model_dump(mode="json")
    current = {row["field_name"]: row for row in ledger if row["is_current"]}
    accepted = {
        row["field_name"]: row for row in ledger
        if row["decision"] == "accepted" and row["source_name"] == "crossref"
        and canonicalize_doi(row["source_record_id"]) == primary
    }
    activate = []
    for field in ("doi", "title", *FIELDS):
        if paper[field] is not None:
            event = current[field]
            require(event["source_name"] == "crossref" and
                    event["active_value_hash"] == value_sha256(paper[field]),
                    "Current field is edited or unverified")
        if field not in FIELDS:
            require(paper[field] == values[field] and current[field] == accepted[field],
                    "Primary identity changed")
        value = values[field]
        if field == "online_date" and not value and paper[field]:
            # Older importers treated DOI registration as online publication.
            # Keep created in the raw record but never invent published-online.
            require(not raw.get("published-online") and
                    paper[field] == records[secondary]["created"]["date-time"][:10],
                    "Online date has independent evidence")
            value = raw["created"]["date-time"][:10]
        if value is None:
            require(paper[field] is None and field not in accepted, "Missing original field")
        else:
            require(accepted[field]["active_value_hash"] == value_sha256(value),
                    "Original field hash mismatch")
            if field in FIELDS and values[field] is not None:
                activate.append(accepted[field]["id"])
    # Keep application-owned translation, enrichment and retrieval history intact.
    raw.update({k: v for k, v in metadata.items() if k not in PUBLIC})
    return tuple(values[f] for f in FIELDS), raw, activate


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def closed_database(path):
    for suffix in ("-wal", "-journal"):
        sidecar = Path(str(path) + suffix)
        require(not sidecar.exists() or not sidecar.stat().st_size, "Close and checkpoint SQLite")


def repair(database, evidence, *, fetch=False, apply=False, backup=None):
    require(not (fetch and apply), "Review the fetched evidence before applying changes")
    closed_database(database)
    mode = "mode=rw" if apply else "mode=ro&immutable=1"
    with closing(sqlite3.connect(database.resolve().as_uri() + "?" + mode, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        if not apply:
            conn.execute("PRAGMA query_only=ON")
        with conn:
            conn.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
            cases = list(conflicts(conn))
            if not cases:
                return {"conflicts": 0, "verified": 0, "updated": 0}
            if fetch:
                fetch_evidence(cases, evidence)
            records = json.loads(evidence.read_text(encoding="utf-8"))["records"]
            plans = {}
            blocked = []
            for paper, metadata, ledger in cases:
                try:
                    plans[paper["id"]] = verify(paper, metadata, ledger, records)
                except (KeyError, TypeError, IndexError, ValueError, AttributeError) as exc:
                    blocked.append({"id": paper["id"], "reason": str(exc)[:100]})
            if apply:
                require(not blocked, "Incomplete evidence. No records changed.")
                require(backup and backup.is_file() and not database.samefile(backup),
                        "A separate backup is required")
                closed_database(backup)
                require(digest(database) == digest(backup), "Backup differs from the database")
                now = datetime.now(UTC).isoformat()
                for pid, (values, raw, activate) in plans.items():
                    conn.execute(
                        """UPDATE papers SET volume=?,issue=?,pages=?,issue_date=?,online_date=?,
                           source_url=?,source_metadata_json=?,updated_at=? WHERE id=?""",
                        (*values, json.dumps(raw, ensure_ascii=False), now, pid),
                    )
                    conn.execute(
                        "UPDATE paper_metadata_provenance SET is_current=0 WHERE paper_id=? "
                        "AND field_name IN (SELECT value FROM json_each(?)) AND is_current=1",
                        (pid, json.dumps(FIELDS)),
                    )
                    conn.executemany(
                        "UPDATE paper_metadata_provenance SET is_current=1 WHERE id=?",
                        [(key,) for key in activate],
                    )
                require(not list(conflicts(conn)), "Unresolved DOI conflict")
                require(not conn.execute("PRAGMA foreign_key_check").fetchone(), "Foreign key")
                require(conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
                        "SQLite integrity check failed")
            return {"conflicts": len(cases), "verified": len(plans), "blocked": blocked,
                    "updated": len(plans) if apply else 0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--database", type=Path, required=True)
    cli.add_argument("--evidence", type=Path, required=True)
    cli.add_argument("--backup", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--apply", action="store_true")
    result = repair(**vars(cli.parse_args()))
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(1 if result.get("blocked") else 0)
