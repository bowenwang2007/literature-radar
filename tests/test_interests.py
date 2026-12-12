"""Local ranking cues must be reproducible from the words a reader sees."""

import json
from pathlib import Path

from eduecon_radar.services.interests import InterestMatcher


def test_natural_language_focus_prefers_specific_overlap():
    match = InterestMatcher(["我关心大学招生中的信息不对称和青年就业"])
    joint, clue = match({"title": "Asymmetric Information in College Admissions"})
    single, _ = match({"title": "University admissions and financial aid"})
    abstract_only, detail = match({"abstract": "We study youth employment."})
    assert joint > single > abstract_only > 0
    assert "大学招生" in clue and "信息不对称" in clue and "题名" in clue
    assert "青年就业" in detail and "摘要" in detail
    for title in ("Youth clubs", "Wage and employment", "Information about universities"):
        assert match({"title": title}) == (0, "")


def test_compound_terms_cross_languages_without_counting_same_concept_twice():
    match = InterestMatcher(["How does information asymmetry affect college admissions?"])
    title = "高校招生中的不对称信息"
    title_only = match({"chinese_title": title})
    assert title_only[0] > 0
    assert title_only == match({
        "title": "Information Asymmetry and College Admission",
        "chinese_title": title,
        "abstract": "college admissions",
    })
    assert InterestMatcher(["政治参与"])({"title": "Political participation and turnout"})[0]


def test_literal_boundaries_and_no_hidden_inputs():
    match = InterestMatcher(["AI", "wage", "local public goods", "school choice", "居住隔离"])
    assert match({"title": "Minimum wages in Britain", "abstract": "Training"}) == (0, "")
    assert match({"title": "Wage-setting and AI"})[0]
    assert match({"title": "Supply of local public goods"})[0]
    assert match({"chinese_abstract": "我们考察了辖区内的居住隔离。"})[0]
    assert match({"title": "Which school", "abstract": "choice"}) == (0, "")
    assert match({
        "title": None, "abstract": "", "reviewer_notes": "AI",
        "processing": {"classification": {"reason": "school choice"}},
        "source_metadata": {"reading_notes": "wage"},
    }) == (0, "")


def test_saved_titles_are_bounded_and_scoped_to_caller():
    history = ["Teacher Turnover and School Construction", "Results from a new study"]
    match = InterestMatcher(["学生贷款"], signals=("labour supply",), examples=history)
    direct = match({"abstract": "We use variations in student loans."})
    saved = match({"title": "教师流动与教育经费"})
    direction = match({"title": "Labor-Supply and Family Structure"})
    assert direct[0] > saved[0] > direction[0] > 0
    assert "保留" in saved[1] and "方向" in direction[1]
    assert match({"title": "School construction in Indonesia"})[0]
    assert match({"title": "Results from a new study"}) == (0, "")
    assert match({"title": "Results from an economics study"}) == (0, "")
    assert match({"title": history[0]}) == (0, "")
    assert InterestMatcher([])({"title": "教师流动与教育经费"}) == (0, "")
    limited = InterestMatcher([], examples=["The effects of a policy"] * 12 + history)
    assert limited({"title": "Teacher turnover"}) == (0, "")


def test_public_citations_show_excerpt_scope_without_inventing_evidence():
    path = Path(__file__).resolve().parents[1] / "config" / "public_papers.json"
    papers = {p["id"]: p for p in json.loads(path.read_text(encoding="utf-8"))}
    match = InterestMatcher(["班级规模", "进口竞争"])
    paper = papers["classroom"]
    score, clue = match({
        "title": paper["title"], "abstract": paper["excerpt"],
        "abstract_source": "publisher_excerpt",
    })
    assert score and "摘要节选" in clue and "班级规模" in clue
    score, clue = match(papers["trade"])
    assert score and "题名" in clue and "摘要" not in clue
