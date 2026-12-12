"""Small end-to-end checks on the same reading controls in both workspaces."""

from datetime import date
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from eduecon_radar.schemas import PaperMetadata
from eduecon_radar.services import profile_store
from eduecon_radar.services.reading_desk import ReadingDesk
from eduecon_radar.ui.collection import WorkspacePool
from eduecon_radar.ui.views.daily_radar import FILTERS
from eduecon_radar.ui.views.paper_library import (
    _library_count,
    _library_papers,
    radar_page,
    resolve_library_scope,
)

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "src/eduecon_radar/ui/app.py"
EDU = "education_economics"


@pytest.fixture
def reading_library(tmp_path):
    from eduecon_radar.db import Database
    from eduecon_radar.services.migration_integrity import migrate_database
    from eduecon_radar.services.profile_registry import load_profile_registry

    db = Database(tmp_path / "updates.db")
    migrate_database(db.path, "production", dry_run=False)
    desk = ReadingDesk(db)
    registry = load_profile_registry().profile(EDU).registry()
    journal = registry.by_key("economics_of_education_review")
    jid = db.upsert_journal(journal.as_journal_config())
    return db, desk, jid, resolve_library_scope(db, EDU)


def test_later_doi_preserves_the_same_paper_but_never_matches_a_different_doi(reading_library):
    from eduecon_radar.services.reading_desk import matches_identity

    db, desk, jid, scope = reading_library
    paper = PaperMetadata(title="College admissions and attendance", issue_date=date(2024, 1, 1))
    pid, _ = db.upsert_paper(paper, jid)
    original = dict(id=pid, title=paper.title, doi=None, abstract=None)
    desk.mark_opened(EDU, original)
    desk.bookmark(EDU, original, True)
    updated = paper.model_copy(update={"doi": "10.1000/attendance", "abstract": "Now available"})
    assert db.upsert_paper(updated, jid) == (pid, False)
    rows, total = radar_page(db, scope, "新动态", [], 5, date.today())
    assert total == 1
    item = rows[0][0]
    assert item["id"] == pid and item["opened"] and item["newly_readable"]
    assert matches_identity(desk.shelf(EDU)[pid], item)
    desk.bookmark(EDU, item, True)
    changed = dict(item, doi="10.1000/unrelated")
    assert not matches_identity(desk.shelf(EDU)[pid], changed)
    desk.mark_opened(EDU, item)
    assert radar_page(db, scope, "新动态", [], 5, date.today())[1] == 0


def test_removing_quick_bookmark_only_keeps_alerts_for_opened_papers(reading_library):
    db, desk, jid, scope = reading_library
    for n in (1, 2):
        paper = PaperMetadata(title=f"Enrollment study {n}", doi=f"10.1000/study-{n}")
        pid, _ = db.upsert_paper(paper, jid)
        item = dict(id=pid, title=paper.title, doi=paper.doi, abstract=None)
        desk.bookmark(EDU, item, True)
        if n == 2:
            desk.mark_opened(EDU, item)
        desk.bookmark(EDU, item, False)
        with db.connect() as conn:
            conn.execute("UPDATE papers SET abstract='Now available' WHERE id=?", (pid,))
    rows, total = radar_page(db, scope, "新动态", [], 5, date.today())
    assert total == 1
    assert rows[0][0]["doi"] == "10.1000/study-2" and rows[0][0]["newly_readable"]


def test_updates_recover_old_papers_and_missing_abstracts_without_repeating(reading_library):
    db, desk, jid, scope = reading_library
    labor = "labor_economics"

    def add(n, title, when, direction=EDU):
        item = PaperMetadata(title=title, doi=f"10.1000/question-{n}", issue_date=date(2024, 1, 1))
        pid, _ = db.upsert_paper(item, jid)
        with db.connect() as conn:
            conn.execute(
                "INSERT INTO sync_runs(started_at,status,profile_id,requested_limit,"
                "matched_paper_ids) VALUES(?,?,?,?,?)",
                (when, "success", direction, 0, f"[{pid}]"),
            )
        return pid

    today = date(2026, 12, 12)
    topics = ["我关心大学招生中的信息不对称和青年就业"]
    old = add(1, "Information asymmetry in college admissions", "2026-09-01")
    fresh = add(2, "Youth employment", "2026-12-05")
    add(1, "Information asymmetry in college admissions", "2026-12-12")
    other = add(3, "University admissions", "2026-12-10", labor)
    profile_store.record_human_reviews(db, profile_id=labor, drafts={other: ("related", "secret")})
    item = _library_papers(db, scope=scope, **FILTERS, paper_ids=(old,))[0]
    desk.mark_opened(EDU, item)
    desk.bookmark(EDU, item, True)
    profile_store.record_human_reviews(db, profile_id=EDU, drafts={old: ("related", "50% done")})

    def updates():
        return radar_page(db, scope, "新动态", topics, 5, today, since="2026-11-01")[0]

    rows = updates()
    assert len(rows) == 1 and rows[0][0]["id"] == fresh and rows[0][0]["older_count"] == 1
    with db.connect() as conn:
        conn.execute("UPDATE papers SET abstract='Now available' WHERE id=?", (old,))
    rows = updates()
    assert rows[0][0]["newly_readable"] and rows[0][0]["human_decision"] == "related"
    assert rows[0][0]["ready_count"] == 1 and rows[0][0]["new_count"] == 1
    desk.mark_opened(EDU, rows[0][0])
    assert len(updates()) == 1
    rows, _ = radar_page(db, scope, "兴趣回看", topics, 8, today)
    assert rows[0][0]["id"] == old and "大学招生" in rows[0][0]["interest_clue"]
    shared = next(p for p, _ in rows if p["id"] == other)
    assert shared["human_decision"] == "undecided" and not shared["reviewer_notes"]
    for search in ["50%", "https://doi.org/10.1000/question-1"]:
        assert _library_count(db, scope=scope, has_status=True, **dict(FILTERS, search=search)) == 1
    assert not _library_count(db, scope=scope, has_status=True, **dict(FILTERS, search="secret"))


def test_unsaved_reading_note_survives_other_page_and_advances_only_once(monkeypatch):
    monkeypatch.delenv("LITERATURE_RADAR_MODE", raising=False)
    app = AppTest.from_file(str(ENTRY), default_timeout=45).run()
    key = next(b.key for b in app.button if str(b.key).startswith("radar_open_"))
    pid = key.split("_")[-1]
    app.button(key=key).click().run()
    control = f"library_review_{EDU}_{pid}"
    app.text_input(key=control + "_note").set_value("revisit").run()
    app.button(key="shelve_" + pid).click().run()
    for view in ("论文库", "今日雷达"):
        app.segmented_control(key="edr_primary_view").set_value(view).run()
        assert not app.error and not app.exception
    assert app.text_input(key=control + "_note").value == "revisit"
    app.button(key=control + "_skip").click().run()
    assert not any(x.key == control + "_note" for x in app.text_input)
    next(b for b in app.button if b.label == "上一篇").click().run()
    assert app.text_input(key=control + "_note").value == "revisit"
    app.button(key=control + "_save").click().run()
    assert not app.error and not app.exception
    assert not any(x.key == control + "_note" for x in app.text_input)
    next(b for b in app.button if b.label == "返回今日雷达").click().run()
    app.segmented_control(key=f"radar_section_{EDU}").set_value("待读书架").run()
    app.button(key=key).click().run()
    assert app.radio(key=control + "_pick").value == "未决定"
    assert app.text_input(key=control + "_note").value == "revisit"


def test_seen_priority_and_stale_suggestions_use_the_same_inputs_as_reading():
    pool = WorkspacePool(ROOT / "config/public_papers.json")
    directory, db = pool.open()
    try:
        scope = resolve_library_scope(db, EDU)
        today = date.today()
        rows, total = radar_page(db, scope, "优先阅读", ["Indonesia"], 5, today)
        first, hits = rows[0]
        assert total == 3 and hits == ["Indonesia"]
        ReadingDesk(db).mark_opened(EDU, first)
        ordered, total = radar_page(db, scope, "优先阅读", ["Indonesia"], 5, today)
        assert total == 3 and ordered[-1][0]["id"] == first["id"]
        assert ordered[0][0]["unseen_count"] == 2 and ordered[-1][0]["opened"]
        assert not ReadingDesk(db).opened("labor_economics")

        profile_store.record_assessment(
            db, profile_id=EDU, paper_id=first["id"], source_run_id=None,
            model_name="test", prompt_version="v1", input_fingerprint="obsolete",
            classification={"decision": "relevant", "screening_basis": "title_and_abstract"},
        )
        filters = dict(FILTERS, auto_decision="相关")
        assert _library_count(db, scope=scope, has_status=True, **filters) == 0
        assert _library_papers(db, scope=scope, **filters) == []
        listed, _ = radar_page(db, scope, "优先阅读", [], 5, today)
        assert not listed[-1][0]["processing"]["classification"]
    finally:
        pool.close(directory)
