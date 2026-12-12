"""A synthetic legacy collision. All changes target temporary databases."""

import json
import shutil
from datetime import date
from pathlib import Path
from runpy import run_path

import pytest

from eduecon_radar.db import Database
from eduecon_radar.schemas import JournalConfig
from eduecon_radar.services.crossref import parse_crossref_item
from eduecon_radar.services.metadata_provenance import record_provenance
from eduecon_radar.services.migration_integrity import migrate_database
from eduecon_radar.services.profile_store import record_human_reviews

repair = run_path(str(Path(__file__).resolve().parents[1] / "scripts/repair_doi_conflicts.py"))[
    "repair"
]


def _item(month):
    doi = f"10.1234/example-{month}"
    return {
        "DOI": doi, "title": ["Fixture masthead"], "ISSN": ["1111-2222"],
        "URL": f"https://doi.org/{doi}", "issue": str(month), "volume": "2",
        "published-print": {"date-parts": [[2020, month, 1]]},
        "created": {"date-time": f"2020-0{month}-01T00:00:00Z"},
    }


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    db = Database(tmp_path_factory.mktemp("legacy") / "lib.db")
    migrate_database(db.path, "production", dry_run=False)
    jid = db.upsert_journal(JournalConfig(name="Example", short_name="E", issn="1111-2222"))
    first, second = _item(1), _item(2)
    incoming = parse_crossref_item(first)
    incoming.online_date = date(2020, 1, 1)
    pid, _ = db.upsert_paper(incoming, jid)
    record_human_reviews(db, profile_id="education_economics", drafts={pid: ("related", "note")})
    with db.connect() as c:
        raw = dict(second, title_translation_provenance={"marker": "local"})
        c.execute(
            """UPDATE papers SET issue=?,issue_date=?,online_date=?,source_url=?,
               source_metadata_json=? WHERE id=?""",
            ("2", "2020-02-01", "2020-02-01", second["URL"], json.dumps(raw), pid),
        )
        for field, value in (
            ("doi", first["DOI"]), ("issue", "2"), ("issue_date", "2020-02-01"),
            ("online_date", "2020-02-01"), ("source_url", second["URL"]),
        ):
            record_provenance(
                c, paper_id=pid, field_name=field, value=value, source_name="crossref",
                source_record_id=second["DOI"], source_priority=70,
                decision="conflict" if field == "doi" else "accepted", reason="test",
                is_current=field != "doi",
            )
    return db.path


@pytest.fixture
def files(tmp_path, original):
    db = tmp_path / "working.db"
    backup = tmp_path / "pre.db"
    evidence = tmp_path / "public.json"
    shutil.copyfile(original, db)
    shutil.copyfile(original, backup)
    evidence.write_text(json.dumps({"records": {_item(i)["DOI"]: _item(i) for i in (1, 2)}}))
    return db, evidence, backup


def test_offline_repair_preserves_review_ledger_and_history(files):
    db, evidence, backup = files
    assert repair(db, evidence)["verified"] == 1
    assert db.read_bytes() == backup.read_bytes()
    assert repair(db, evidence, apply=True, backup=backup)["updated"] == 1
    with Database(db).connect() as c:
        p = c.execute("SELECT * FROM papers").fetchone()
        assert p["issue"] == "1" and p["issue_date"] == "2020-01-01"
        assert p["online_date"] is None  # The deposit date was not an online publication.
        assert p["source_url"] == _item(1)["URL"]
        meta = json.loads(p["source_metadata_json"])
        assert meta["DOI"] == _item(1)["DOI"] == p["doi"]
        assert meta["title_translation_provenance"]["marker"] == "local"
        review = c.execute("SELECT * FROM paper_profile_reviews").fetchone()
        assert review["human_note"] == "note" and review["paper_id"] == p["id"]
        current = c.execute("SELECT * FROM paper_metadata_provenance WHERE is_current=1")
        assert {r["source_record_id"] for r in current} == {_item(1)["DOI"]}
        assert c.execute(
            "SELECT 1 FROM paper_metadata_provenance WHERE decision='conflict'"
        ).fetchone()
    assert repair(db, evidence)["conflicts"] == 0


def test_repair_requires_untouched_independent_backup(files):
    db, evidence, backup = files
    with pytest.raises(ValueError, match="backup"):
        repair(db, evidence, apply=True, backup=db)
    with Database(db).connect() as c:
        c.execute("UPDATE paper_profile_reviews SET human_note='edited'")
    with pytest.raises(ValueError, match="Backup differs"):
        repair(db, evidence, apply=True, backup=backup)
    assert repair(db, evidence)["conflicts"] == 1


@pytest.mark.parametrize("change", [{"ISSN": ["9999-0000"]}, {"issue": "9"}, {"abstract": "new"}])
def test_incomplete_or_changed_evidence_cannot_modify_records(files, change):
    db, evidence, backup = files
    data = json.loads(evidence.read_text())
    data["records"][_item(1)["DOI"]].update(change)
    evidence.write_text(json.dumps(data))
    assert repair(db, evidence)["blocked"]
    with pytest.raises(ValueError, match="Incomplete evidence"):
        repair(db, evidence, apply=True, backup=backup)
    assert db.read_bytes() == backup.read_bytes()
