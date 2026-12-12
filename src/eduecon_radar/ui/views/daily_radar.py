"""The daily paper-first view. Ranking uses local evidence only."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

import streamlit as st

from eduecon_radar.services.deepseek import BATCH_REQUEST_LIMIT
from eduecon_radar.services.reading_desk import (
    ReadingDesk,
    identity,
    matches_identity,
    parse_topics,
    to_ris,
    tracking_window,
    update_watch,
)
from eduecon_radar.services.ui_labels import zh_auto_decision, zh_human_decision
from eduecon_radar.ui.views import paper_library

FILTERS = dict(
    journal="全部",
    abstract_state="全部",
    decision="全部",
    auto_decision="全部",
    year="全部",
    search="",
)


def _view(name):
    st.session_state["radar_nav"] = name
    st.rerun()


def _watch_controls(database, queue, settings, profile, journals, defaults):
    desk = ReadingDesk(database)
    pid = profile.profile_id
    watch = desk.watch(pid)
    first_visit = not watch and not desk.get("resume/" + pid) and not desk.opened(pid)
    if first_visit:
        with database.connect() as conn:
            first_visit = not conn.execute(
                "SELECT 1 FROM sync_runs WHERE profile_id=? LIMIT 1", (pid,)
            ).fetchone()
    with st.expander("关注范围与更新", expanded=first_visit), \
            st.form("watch_" + pid):
        if not watch:
            st.caption("选好期刊，保存后即查近 30 天。以后打开这个方向即可接着看。")
        selected = st.multiselect(
            "关注期刊",
            list(journals),
            default=[k for k in watch.get("journals", defaults) if k in journals],
            format_func=lambda k: journals[k].canonical_name,
        )
        topics = st.text_input(
            "想关注什么（可选）",
            placeholder="例如，大学招生中的信息不对称和青年就业",
            value="，".join(watch.get("topics", [])),
            max_chars=240,
            help="可以写一句研究问题，或用逗号分隔短语。结合中英文题名和摘要排序，不排除其他论文。",
        )
        auto = st.checkbox("打开本方向时自动检查更新", value=watch.get("automatic", True))
        analyze = False
        if getattr(settings, "deepseek_api_key", None):
            analyze = st.checkbox(
                "为新论文自动翻译与初筛（付费）", value=watch.get("analyze", False),
                help=f"使用本机 DeepSeek，每次更新最多 {BATCH_REQUEST_LIMIT} 次请求，含重试。",
            )
        st.caption(
            "日常回查 7 天，每周扩大到 30 天以补收延迟记录。关闭程序后暂停。"
            "关闭 AI 时每天每个方向最多顺带查 5 篇公开摘要。"
        )
        if st.form_submit_button("保存关注范围" if watch else "保存并检查更新", type="primary"):
            if selected:
                desk.save_watch(pid, selected, parse_topics(topics), auto, date.today(),
                                analyze=analyze)
                st.session_state["first_check_" + pid] = not watch or set(
                    watch["journals"]
                ) != set(selected)
                st.rerun()
            st.warning("请至少选择一本期刊。")
    if not watch:
        return []
    keys = watch["journals"]
    if any(k not in journals for k in keys):
        st.warning("关注列表中有期刊已移出目录，请重新保存关注范围。")
        return watch["topics"]
    selected = [journals[k] for k in keys]
    today = date.today()
    since, frontier, last = tracking_window(database, queue, pid, watch, today)
    coverage = f"已查至 {frontier}" if frontier else f"从 {since} 起追踪"
    status, button = st.columns([5, 1], vertical_alignment="center")
    latest = ""
    if last and last["status"] == "success" and last["phase"] == "done":
        latest = " · " + last["progress"]
    status.write(f"关注 {len(keys)} 本期刊 · {coverage}{latest}")
    manual = button.button("检查更新", key="check_" + pid)
    if st.session_state.pop("first_check_" + pid, False) or watch["automatic"] or manual:
        if not getattr(settings, "deepseek_api_key", None):
            watch = dict(watch, analyze=False)
        job_id = update_watch(database, queue, pid, watch, selected, today,
                              retry_partial=manual, window=(since, frontier, last))
        if not last or job_id != last["id"]:
            queue.start(settings)
            st.rerun()
        if manual:
            st.toast("今天的检索已完成" if frontier == today else "本次更新尚未完成")
    if last and last["status"] in {"partial", "failed"}:
        st.warning("部分期刊未查完整，已保留找到的论文。点「检查更新」可重试这段日期。")
    return watch["topics"]


def direction_terms(profile):
    """Use only literal topic phrases already defined by this direction."""
    return tuple(dict.fromkeys(
        phrase.strip() for topic in profile.subject_signals.get("topics", ())
        for phrase in re.split(r",| and ", topic) if phrase.strip()
    ))


def render(database, settings, profile, queue, journals, defaults, *, fetching=False):
    hosted = getattr(settings, "hosted", False)
    desk = ReadingDesk(database)
    pid = profile.profile_id
    scope = paper_library.resolve_library_scope(database, pid)
    focus_key = "radar_focus_" + pid
    history_key = "radar_history_" + pid
    queue_key = "radar_queue_" + pid
    focused = st.session_state.get(focus_key)
    # Freeze the start of this reading round, so a click never clears the rest.
    anchor_key = "radar_since_" + pid
    if anchor_key not in st.session_state:
        st.session_state[anchor_key] = desk.get("last_read/" + pid)
    since = st.session_state[anchor_key]

    def remember(target, history, remaining):
        st.session_state.pop("last_radar_open", None)
        st.session_state[history_key] = history
        st.session_state[queue_key] = remaining
        st.session_state[focus_key] = target
        desk.put("resume/" + pid, target)

    def open_paper(paper, remaining):
        remember({"paper": paper["id"], "identity": identity(paper)}, [], remaining)

    if focused:
        papers = paper_library._library_papers(
            database, **FILTERS, scope=replace(scope, shared=True), paper_ids=(focused["paper"],)
        )
        history = st.session_state.get(history_key, [])
        remaining = st.session_state.get(queue_key, [])
        with st.container(horizontal=True):
            if (
                st.button("返回今日雷达", type="tertiary")
                or not papers or not matches_identity(focused["identity"], papers[0])
            ):
                st.session_state.pop(focus_key)
                st.rerun()
            if history and st.button("上一篇", type="tertiary"):
                remember(history[-1], history[:-1], [focused, *remaining])
                st.rerun()

        def advance():
            if remaining:
                remember(remaining[0], [*history, focused], remaining[1:])
            else:
                st.session_state.pop(focus_key, None)
            st.rerun()

        if st.session_state.get("last_radar_open") != (pid, focused):
            desk.mark_opened(pid, papers[0])
            st.session_state["last_radar_open"] = (pid, focused)
        paper_library._render_paper_card(
            database, settings, papers[0], profile, opened=True,
            advance=advance, has_next=bool(remaining),
        )
        return

    if message := st.session_state.pop("radar_notice_" + pid, None):
        st.toast(message)
    if hosted:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown('<h2 class="radar-heading">今日雷达</h2>', unsafe_allow_html=True)
            interests = st.popover("调整关注问题")
        with interests:
            interest = st.text_input(
                "想关注什么", key="visit_topic_" + pid, max_chars=160,
                value=st.session_state.get("guest_interest_" + pid, ""),
                placeholder="如教师增值、班级规模",
            )
            st.session_state["guest_interest_" + pid] = interest
            st.caption("只在共用书目中调整阅读顺序，不发起实时检索。")
            topics = parse_topics(interest)
        st.caption("共四篇已发表论文，按方向展示。判断、备注与收藏只在本次会话保留，离开前可导出。")
    else:
        st.markdown('<h2 class="radar-heading">今日雷达</h2>', unsafe_allow_html=True)
        topics = _watch_controls(database, queue, settings, profile, journals, defaults)
    resume = desk.get("resume/" + pid)
    if resume:
        last = paper_library._library_papers(
            database,
            **FILTERS,
            scope=replace(scope, shared=True),
            paper_ids=(resume["paper"],),
            summary_only=True,
        )
        if (
            last and last[0]["human_decision"] == "undecided"
            and matches_identity(resume["identity"], last[0])
            and st.button(
                "接着读 · " + str(last[0].get("chinese_title") or last[0]["title"]),
                key="continue_" + pid,
            )
        ):
            if resume.get("run") and not hosted:
                st.session_state["just_fetched_run"] = resume["run"]
                st.session_state[f"local_review_target_{resume['run']}"] = resume["paper"]
                _view("文献工作台")
            upcoming, _ = paper_library.radar_page(
                database, scope, "优先阅读", topics, 5, date.today(),
                signals=direction_terms(profile), since=since,
            )
            open_paper(last[0], [
                {"paper": other["id"], "identity": identity(other)}
                for other, _ in upcoming if other["id"] != last[0]["id"]
            ])
            st.rerun()
    choices = ["优先阅读", "待读书架"] if hosted else [
        "优先阅读", "新动态" if since else "本周新收", "近期发表", "待读书架"
    ]
    if topics and not hosted:
        choices.append("兴趣回看")
    section_key = "radar_section_" + pid
    previous = st.session_state.get(section_key) or st.session_state.get("last_section_" + pid)
    if previous not in choices:
        st.session_state[section_key] = "优先阅读"
    elif section_key not in st.session_state:
        st.session_state[section_key] = previous
    section = (
        st.segmented_control(
            "阅读视图",
            choices,
            key="radar_section_" + pid,
            label_visibility="collapsed",
        )
        or "优先阅读"
    )
    st.session_state["last_section_" + pid] = section
    size_key = f"radar_size_{pid}_{section}"
    size = st.session_state.get(size_key, 5)
    revisiting = False
    shelf = desk.shelf(pid)
    if section == "待读书架":
        papers = (
            paper_library._library_papers(
                database, **FILTERS, scope=replace(scope, shared=True), paper_ids=tuple(shelf)
            )
            if shelf
            else []
        )
        records = {p["id"]: p for p in papers if matches_identity(shelf[p["id"]], p)}
        matcher = paper_library.reading_interests(database, scope, topics, (), {})
        for item in records.values():
            item["interest_clue"] = matcher(item)[1]
        selected = [(records[k], []) for k in shelf if k in records]
        if topics:
            selected.sort(key=lambda pair: not pair[0]["interest_clue"])
        total = len(selected)
        if selected:
            st.download_button(
                f"导出书架 · {len(selected)} 篇 RIS",
                to_ris([p for p, _ in selected]),
                file_name=f"{pid}_reading.ris",
                mime="application/x-research-info-systems",
            )
        else:
            st.info("书架还是空的。点论文旁的「＋待读」即可收藏。")
    else:
        selected, total = paper_library.radar_page(
            database, scope, section, topics, size, date.today(),
            signals=direction_terms(profile), since=since,
        )
        notes = {
            "近期发表": "近 30 天发表、仍待你判断的论文，按库中发表日期排列。",
            "本周新收": "近 7 天首次检索到、仍待你判断的论文，按本方向首次收录日期排列。",
            "新动态": "上次阅读后新收的论文，以及看过或收藏后补齐摘要的论文。",
            "兴趣回看": "按当前关注的问题回看收藏、已读和其他方向的书目。仅显示这个方向的判断。",
            "优先阅读": "结合关注问题、保留的文献与初筛，优先展示未读。",
        }
        if fetching and not total and section in ("优先阅读", "新动态", "本周新收"):
            st.caption("正在查找论文，结果会自动出现在这里。")
            return
        if section == "优先阅读" and not total:
            filters = dict(FILTERS, decision="相关")
            total = paper_library._library_count(database, **filters, scope=scope, has_status=True)
            if total:
                revisiting = True
                saved = paper_library._library_papers(
                    database, **filters, scope=scope, limit=size, summary_only=True,
                )
                selected = [(paper, []) for paper in saved]
                st.caption(f"本方向的待审论文已处理完。你曾标为相关的 {total} 篇论文可随时重读。")
        if not revisiting and selected:
            unseen = selected[0][0]["unseen_count"]
            first = selected[0][0]
            if section in ("优先阅读", "新动态") and not hosted:
                updates = []
                if first["new_count"]:
                    period = "上次阅读后" if since else "近 7 天"
                    updates.append(f"{period}新收 {first['new_count']} 篇")
                    if first["older_count"]:
                        updates.append(f"其中 {first['older_count']} 篇已发表超过 30 天")
                if first["ready_count"]:
                    updates.append(f"{first['ready_count']} 篇已补摘要")
                if section == "优先阅读":
                    updates.append(f"{unseen} 篇未浏览")
                st.caption(" · ".join(updates) if updates else notes[section])
            elif section == "优先阅读":
                st.caption(f"{unseen} 篇未浏览 · {total - unseen} 篇已浏览待判断 · 点击题名阅读")
            else:
                st.caption(notes[section])
        if not selected:
            if section in ("新动态", "本周新收"):
                st.caption("暂时没有新的阅读动态。已读文章可在论文库找回。")
                return
            if section == "兴趣回看":
                st.caption("暂时没找到与当前关注问题相符的旧文。可在关注范围中换个说法。")
                return
            if not hosted and not desk.watch(pid) and not resume and section == "优先阅读":
                st.caption("也可以在文献工作台按指定日期检索。")
            else:
                st.info("这个范围内暂时没有待判断的论文。")
            if hosted and st.button("浏览全部方向的论文"):
                st.session_state["library_scope_picker"] = "全部方向"
                _view("论文库")
            if not hosted and st.button("前往文献工作台"):
                _view("文献工作台")
    visible = selected[:size]
    for index, (paper, _) in enumerate(visible):
        with st.container(border=True, key=f"radar_card_{paper['id']}"):
            pub_date = str(paper.get("publication_date") or "")
            if pub_date > date.today().isoformat():
                pub_date = "预排刊期 " + pub_date
            meta, save = st.columns([8, 1], vertical_alignment="center")
            meta.caption(" · ".join(filter(None, [paper.get("journal"), pub_date])))
            marked = matches_identity(shelf.get(paper["id"]), paper)
            if save.button(
                "已收藏" if marked else "＋待读", key=f"quick_shelf_{paper['id']}",
                type="tertiary", help="移出待读书架" if marked else "加入待读书架",
            ):
                desk.bookmark(pid, paper, not marked)
                st.rerun()
            title = paper_library._clean_title(paper.get("chinese_title") or paper["title"])
            st.button(
                title,
                key=f"radar_open_{paper['id']}",
                type="tertiary",
                help="查看摘要、人工决定与阅读笔记",
                on_click=open_paper, args=(paper, [
                    {"paper": other["id"], "identity": identity(other)}
                    for other, _ in visible[index + 1:]
                ]),
            )
            classification = paper["processing"]["classification"]
            basis = classification.get("screening_basis")
            evidence = {
                "title_only": "仅标题",
                "title_and_abstract": "标题与摘要",
                "deterministic_metadata_rule": "书目规则",
            }.get(basis, "依据未记录")
            clue = paper.get("interest_clue")
            reasons = [clue] if clue and (not hosted or topics) else []
            if paper.get("other_journals"):
                reasons.insert(0, "共用论文库")
            if paper.get("newly_readable"):
                reasons.insert(0, "已补摘要")
            if paper.get("opened"):
                reasons.insert(0, "已浏览")
            if hosted:
                reasons.append("期刊摘要节选" if paper.get("abstract") else "仅题名")
            elif classification.get("decision"):
                reasons.append(
                    f"初筛{zh_auto_decision(classification['decision'])}（{evidence}）"
                )
            else:
                reasons.append("有英文摘要" if paper.get("abstract") else "仅有题名")
            if (section in ("待读书架", "兴趣回看") or revisiting
                    or paper.get("human_decision") != "undecided"):
                reasons.insert(0, "我的决定：" + zh_human_decision(paper["human_decision"]))
            if paper.get("added") and not hosted:
                stamp = "旧文新收" if paper["previously_published"] else "新收"
                reasons.insert(0, f"{paper['added']} {stamp}")
            st.caption(" · ".join(reasons))
    if size < total and st.button(f"继续浏览（还有 {total - size} 篇）"):
        st.session_state[size_key] = size + 5
        st.rerun()
