"""Local reading cues, based only on words in the visible title or abstract."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Keep these phrases narrow. In particular, "employment" alone is not evidence
# of *youth* employment, and financial information is not asymmetric information.
_CONCEPTS = {
    "大学招生": ("高校招生", "大学录取", "高校录取", "college admissions", "college admission",
             "university admissions", "university admission", "admission to college"),
    "大学申请": ("高校申请", "college applications", "college application",
             "university applications"),
    "学生资助": ("助学金", "student aid", "student financial aid", "need based aid"),
    "学生贷款": ("助学贷款", "student loan", "student loans", "student debt"),
    "教育机会": ("educational opportunity", "educational opportunities", "access to education"),
    "信息不对称": ("不对称信息", "信息不对等", "information asymmetry",
              "information asymmetries", "asymmetric information"),
    "青年就业": ("年轻人就业", "youth employment", "employment of young people",
             "employment of young adults", "youth labor market", "youth labor markets"),
    "青年失业": ("youth unemployment", "unemployment among young people"),
    "高等教育": ("高教", "higher education", "tertiary education"),
    "教育回报": ("教育收益率", "returns to schooling", "returns to education"),
    "人力资本": ("human capital",),
    "教育政策": ("education policy", "education policies", "educational policy"),
    "教育财政": ("教育经费", "school finance", "education finance", "school funding"),
    "择校": ("学校选择", "school choice"),
    "教师流动": ("教师流失", "教师离职", "teacher turnover", "teacher mobility",
             "teacher attrition"),
    "教师质量": ("teacher quality",),
    "教师增值": ("teacher value added",),
    "班级规模": ("班额", "class size", "class sizes"),
    "学前教育": ("幼儿教育", "preschool education", "early childhood education"),
    "最低工资": ("minimum wage", "minimum wages"),
    "性别工资差距": ("性别薪酬差距", "gender wage gap", "gender pay gap"),
    "劳动供给": ("劳动力供给", "labor supply"),
    "求职": ("工作搜寻", "job search"),
    "代际流动": ("代际流动性", "intergenerational mobility"),
    "收入不平等": ("收入差距", "income inequality"),
    "进口竞争": ("import competition",),
    "风险偏好": ("risk preferences", "risk preference"),
    "时间偏好": ("time preferences", "time preference"),
    "损失厌恶": ("loss aversion",),
    "信念更新": ("belief updating", "updating beliefs"),
    "选举问责": ("electoral accountability",),
    "竞选资金": ("竞选融资", "campaign finance"),
    "政治参与": ("political participation",),
}
_ALIASES = {term: key for key, aliases in _CONCEPTS.items() for term in (key, *aliases)}
_BREAKS = re.compile(
    r"[,;，；、。?!？\n]|我(?:更|主要|特别)?(?:想了解|关心|关注|感兴趣的是)|如何|是否|以及|"
    r"中的|对于|影响|之间|(?<!参)与|(?<!共)和|(?<!涉)及|"
    r"\b(?:and|or|how|does|do|affects?|influences?|(?:i am )?interested in|effects? of)\b"
)
_GENERIC = {
    "the", "and", "for", "from", "with", "into", "among", "policy", "policies", "evidence",
    "impact", "impacts", "effects", "effect", "data", "study", "research", "economic",
    "economics", "results", "analysis", "new", "using", "paper", "market", "markets", "field",
    "united", "states", "based", "experiments", "研究", "影响", "经济", "政策", "实证研究", "数据",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("labour", "labor")
    text = text.replace("-", " ")
    if not text.isascii():
        text = re.sub("[‐‑–—]", " ", text)
    return " ".join(text.split())


def _pattern(term: str) -> re.Pattern:
    left = r"(?<![a-z0-9])" if term[0].isascii() else ""
    right = r"(?![a-z0-9])" if term[-1].isascii() else ""
    return re.compile(left + re.escape(term) + right)


_KNOWN = {term: _pattern(term) for term in _ALIASES}


def _concepts(text: str):
    for term, pattern in _KNOWN.items():
        if term in text and pattern.search(text):
            yield _ALIASES[term]


def _interests(text: str):
    """Preserve a user phrase as a unit; never OR together its individual words."""
    for part in _BREAKS.split(text):
        part = part.strip(" :的")
        if len(part) < 2 or part in _GENERIC:
            continue
        if part in _ALIASES:
            yield _ALIASES[part]
        elif known := list(_concepts(part)):
            yield from known
        elif len(part) <= 46:
            yield part


def _from_title(title: str):
    yield from _concepts(title)
    # Only learn concrete adjacent phrases from saved papers. A single common
    # word, a personal note or an AI rationale never becomes a preference.
    for part in _BREAKS.split(title):
        words = part.split()
        for left, right in zip(words, words[1:], strict=False):
            phrase = f"{left} {right}"
            if (
                left not in _GENERIC and right not in _GENERIC
                and re.fullmatch("[a-z]{4,18} [a-z]{4,18}", phrase)
            ):
                yield _ALIASES.get(phrase, phrase)


class InterestMatcher:
    """Compile once per direction. The ordinal weight is only for ordering rows."""

    def __init__(
        self, topics: list[str], signals: tuple[str, ...] = (), examples: list[str] | None = None,
    ):
        direct = {key for topic in topics for key in _interests(_normalize(topic))}
        self._examples = {
            _normalize(title) for title in (examples or [])[:12] if title and title.strip()
        }
        counts = Counter()
        for title in sorted(self._examples):
            counts.update(dict.fromkeys(_from_title(title), 1))
        saved = {key for key, _ in counts.most_common(10)}
        direction = {
            _ALIASES.get(term, term) for signal in signals
            if len(term := _normalize(signal)) >= 2 and term not in _GENERIC
        }
        self._groups = []
        for keys in (direct, saved, direction):
            self._groups.append({
                key: [(term, _pattern(term)) for term in (key, *_CONCEPTS.get(key, ()))]
                for key in sorted(keys, key=lambda s: (-len(s), s))
            })

    def __call__(self, paper: dict) -> tuple[int, str]:
        title = _normalize(paper.get("title") or "")
        zh = _normalize(paper.get("chinese_title") or "")
        titles = title + "\n" + zh
        abstracts = _normalize(paper.get("abstract") or "") + "\n" + _normalize(
            paper.get("chinese_abstract") or ""
        )
        excerpt = paper.get("abstract_source") == "publisher_excerpt"
        # A title mention outranks a mention only in the abstract. Repetition,
        # bilingual copies and multiple aliases of the same idea count once.
        for i, group in enumerate(self._groups):
            if i == 1 and (title in self._examples or zh in self._examples):
                continue
            hits = {}
            for source, text in (("题名", titles), ("摘要节选" if excerpt else "摘要", abstracts)):
                for key, patterns in group.items():
                    if key not in hits and any(t in text and p.search(text) for t, p in patterns):
                        hits[key] = source
            if hits:
                first = next(iter(hits.values()))
                label = ("你的关注", "与保留文献的交集", "方向线索")[i]
                terms = "、".join([k for k in hits if hits[k] == first][:2])
                extra = (2 if i == 0 else 1) if len(hits) > 1 else 0
                weight = (8, 4, 1)[i] + extra + int(first == "题名")
                return weight, f"{label} · {first}涉及「{terms}」"
        return 0, ""
