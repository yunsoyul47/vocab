import base64
import html
import io
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="VOCA",
    page_icon="📘",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
BACKUP_DIR = DATA_DIR / "backups"
VOCAB_PATH = DATA_DIR / "vocab.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATA = {
    "source": "Week 1 [수능 어원별 VOCA]",
    "days": {
        "DAY 01": [
            {"no": 1, "word": "input", "meaning": "입력하다, 투입, 입력", "important": False, "wrong": False, "reviewed": False},
            {"no": 2, "word": "output", "meaning": "출력하다, 생산량, 산출", "important": False, "wrong": False, "reviewed": False},
            {"no": 3, "word": "import", "meaning": "수입하다, 들여오다", "important": True, "wrong": False, "reviewed": False},
        ],
    },
}

SUSPICIOUS_PAIRS: Dict[str, List[str]] = {
    "deliver": ["불만"],
    "invade": ["침례"],
    "emerge": ["응급"],
    "adapt": ["입양"],
    "adopt": ["적응"],
}


def check_suspicious(word: str, meaning: str) -> str:
    w = (word or "").strip().lower()
    m = (meaning or "").strip()
    if not m:
        return "뜻 없음"
    if not re.search(r"[가-힣]", m):
        return "한글 없음"
    for kw in SUSPICIOUS_PAIRS.get(w, []):
        if kw in m:
            return f"'{kw}' 의심"
    if re.search(r"[\[\]()]{2,}|TODO|확인필요", m, re.IGNORECASE):
        return "기호/메모 의심"
    return ""


MOBILE_CSS = (
    "<style>"
    "@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');"
    "html, body, [class*='css'] { font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, system-ui, sans-serif; font-variant-numeric: tabular-nums; }"
    ".block-container { max-width: 540px !important; padding-top: 1.1rem !important; padding-bottom: 4.5rem !important; padding-left: 0.9rem !important; padding-right: 0.9rem !important; }"
    "header[data-testid='stHeader'] { background: transparent; }"
    "#MainMenu, footer { visibility: hidden; }"
    ".app-header { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.75rem; }"
    ".app-title { font-size: 1.45rem; font-weight: 800; letter-spacing: -0.03em; color: #0f172a; margin: 0; }"
    ".app-sub { font-size: 0.82rem; color: #64748b; font-weight: 600; }"
    ".stTabs [data-baseweb='tab-list'] { gap: 6px; background: #f1f5f9; padding: 4px; border-radius: 14px; }"
    ".stTabs [data-baseweb='tab'] { flex: 1; border-radius: 10px; padding: 8px 6px; font-weight: 700; font-size: 0.88rem; }"
    ".stTabs [aria-selected='true'] { background: #ffffff !important; color: #0f172a !important; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); }"
    ".voca-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 14px 16px; margin-bottom: 8px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }"
    ".voca-card.suspect { background: #fef2f2; border: 1.5px solid #ef4444; }"
    ".voca-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; white-space: nowrap; font-size: 0.74rem; font-weight: 700; color: #64748b; margin-bottom: 4px; }"
    ".suspect-badge { color: #dc2626; background: #fee2e2; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; }"
    ".voca-word { font-size: 1.18rem; font-weight: 800; color: #0f172a; }"
    ".voca-meaning { font-size: 0.95rem; color: #334155; margin-top: 2px; line-height: 1.4; }"
    ".masked { color: #94a3b8; letter-spacing: 0.14em; user-select: none; }"
    ".quiz-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 18px; padding: 18px 16px; margin-bottom: 12px; }"
    ".quiz-tag { font-size: 0.75rem; font-weight: 700; color: #2563eb; margin-bottom: 6px; }"
    ".quiz-prompt { font-size: 1.35rem; font-weight: 800; color: #0f172a; line-height: 1.35; }"
    ".stButton > button, .stFormSubmitButton > button { min-height: 44px; border-radius: 12px; font-weight: 700; }"
    "@media (prefers-color-scheme: dark) {"
    "  .app-title, .voca-word, .quiz-prompt { color: #f8fafc; }"
    "  .voca-card, .quiz-card { background: #111827; border-color: #1f2937; }"
    "  .voca-card.suspect { background: #450a0a; border-color: #f87171; }"
    "  .suspect-badge { color: #fecaca; background: #7f1d1d; }"
    "  .voca-meaning { color: #cbd5e1; }"
    "  .stTabs [data-baseweb='tab-list'] { background: #1e293b; }"
    "  .stTabs [aria-selected='true'] { background: #0f172a !important; color: #f8fafc !important; }"
    "}"
    "</style>"
)
st.markdown(MOBILE_CSS, unsafe_allow_html=True)


def render_voca_card(day: str, no: int, word: str, meaning: str, hide_mode: str, reason: str = "") -> None:
    w_safe = '<span class="masked">••••••</span>' if hide_mode == "단어 숨김" else html.escape(word)
    m_safe = '<span class="masked">••••••</span>' if hide_mode == "뜻 숨김" else html.escape(meaning)
    d_safe = html.escape(day)
    cls = "voca-card suspect" if reason else "voca-card"
    badge = f'<span class="suspect-badge">{html.escape(reason)}</span>' if reason else ""
    card_html = (
        f'<div class="{cls}">'
        f'<div class="voca-meta"><span>{d_safe} · #{int(no)}</span>{badge}</div>'
        f'<div class="voca-word">{w_safe}</div>'
        f'<div class="voca-meaning">{m_safe}</div>'
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_quiz_card(idx: int, day: str, no: int, mode: str, prompt: str) -> None:
    quiz_html = (
        '<div class="quiz-card">'
        f'<div class="quiz-tag">Q{int(idx)} · {html.escape(day)} #{int(no)} · {html.escape(mode)}</div>'
        f'<div class="quiz-prompt">{html.escape(prompt)}</div>'
        "</div>"
    )
    st.markdown(quiz_html, unsafe_allow_html=True)


def normalize_day_name(day_str: str) -> str:
    s = re.sub(r"\s+", " ", str(day_str).strip().upper())
    m_bonus = re.match(r"^BONUS\s*0?(\d+)(?:\s*[-_]\s*(\d+))?$", s)
    if m_bonus:
        part = f"-{int(m_bonus.group(2))}" if m_bonus.group(2) else ""
        return f"BONUS {int(m_bonus.group(1)):02d}{part}"
    m = re.search(r"(\d+)", s)
    return f"DAY {int(m.group(1)):02d}" if m else s


def validate_and_normalize_schema(data: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("days"), dict):
        return False, "JSON 형식이 올바르지 않습니다.", {}

    source = str(data.get("source", "My Vocab")).strip() or "My Vocab"
    days_map: Dict[str, List[Dict[str, Any]]] = {}

    for raw_day, items in data["days"].items():
        if not isinstance(items, list):
            return False, f"{raw_day} 항목이 리스트가 아닙니다.", {}
        day_key = normalize_day_name(raw_day)
        days_map.setdefault(day_key, [])
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                return False, f"{day_key} {idx}번째 항목 오류", {}
            word = str(item.get("word", "")).strip()
            meaning = str(item.get("meaning", "")).strip()
            if not word or not meaning:
                return False, f"{day_key} {idx}번째 단어/뜻 누락", {}
            try:
                no = int(item.get("no", idx))
            except ValueError:
                no = idx
            days_map[day_key].append(
                {
                    "no": no,
                    "word": word,
                    "meaning": meaning,
                    "important": bool(item.get("important", False)),
                    "wrong": bool(item.get("wrong", False)),
                    "reviewed": bool(item.get("reviewed", False)),
                }
            )

    return True, "OK", {"source": source, "days": days_map}


def vocab_to_dataframe(vocab: Dict[str, Any]) -> pd.DataFrame:
    rows = [
        {
            "day": day,
            "no": int(it.get("no", 1)),
            "word": it.get("word", ""),
            "meaning": it.get("meaning", ""),
            "important": bool(it.get("important", False)),
            "wrong": bool(it.get("wrong", False)),
            "reviewed": bool(it.get("reviewed", False)),
        }
        for day, items in vocab.get("days", {}).items()
        for it in items
    ]
    if not rows:
        return pd.DataFrame(columns=["day", "no", "word", "meaning", "important", "wrong", "reviewed"])
    return pd.DataFrame(rows)


def dataframe_to_vocab(df: pd.DataFrame, source: str) -> Dict[str, Any]:
    days: Dict[str, List[Dict[str, Any]]] = {}
    for _, row in df.iterrows():
        raw_word = row.get("word")
        raw_meaning = row.get("meaning")
        if pd.isna(raw_word) or pd.isna(raw_meaning):
            continue
        word = str(raw_word).strip()
        meaning = str(raw_meaning).strip()
        if not word or not meaning or word.lower() == "nan" or meaning.lower() == "nan":
            continue
        raw_day = row.get("day", "DAY 01")
        day_key = normalize_day_name("DAY 01" if pd.isna(raw_day) else raw_day)
        try:
            no = int(row.get("no", 1))
        except Exception:
            no = len(days.get(day_key, [])) + 1
        days.setdefault(day_key, []).append(
            {
                "no": no,
                "word": word,
                "meaning": meaning,
                "important": bool(row.get("important", False)) if pd.notna(row.get("important")) else False,
                "wrong": bool(row.get("wrong", False)) if pd.notna(row.get("wrong")) else False,
                "reviewed": bool(row.get("reviewed", False)) if pd.notna(row.get("reviewed")) else False,
            }
        )
    return {"source": source, "days": days}


def csv_text_to_vocab(csv_text: str, source: str) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as e:
        return False, f"CSV 오류: {e}", {}
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"day", "no", "word", "meaning"}.issubset(set(df.columns)):
        return False, "day, no, word, meaning 컬럼이 필요합니다.", {}
    return validate_and_normalize_schema(dataframe_to_vocab(df, source))


def merge_vocab(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, List[Dict[str, Any]]] = {
        d: [dict(it) for it in items] for d, items in base.get("days", {}).items()
    }

    for day, in_items in incoming.get("days", {}).items():
        if day not in result:
            result[day] = []
            for it in in_items:
                copy_it = dict(it)
                copy_it.setdefault("reviewed", False)
                result[day].append(copy_it)
            continue

        base_items = result[day]
        by_word = {it["word"].lower(): i for i, it in enumerate(base_items)}
        by_no = {it["no"]: i for i, it in enumerate(base_items)}

        for new_it in in_items:
            w_key = new_it["word"].lower()
            if w_key in by_word:
                i = by_word[w_key]
                base_items[i].update(
                    {
                        "no": new_it["no"],
                        "word": new_it["word"],
                        "meaning": new_it["meaning"],
                        "important": new_it.get("important", base_items[i].get("important", False)),
                        "wrong": new_it.get("wrong", base_items[i].get("wrong", False)),
                        "reviewed": False,
                    }
                )
            elif new_it["no"] in by_no:
                i = by_no[new_it["no"]]
                base_items[i].update(
                    {
                        "word": new_it["word"],
                        "meaning": new_it["meaning"],
                        "important": new_it.get("important", base_items[i].get("important", False)),
                        "wrong": new_it.get("wrong", base_items[i].get("wrong", False)),
                        "reviewed": False,
                    }
                )
            else:
                copy_it = dict(new_it)
                copy_it.setdefault("reviewed", False)
                base_items.append(copy_it)
                by_word[w_key] = len(base_items) - 1
                by_no[new_it["no"]] = len(base_items) - 1

    return {"source": incoming.get("source") or base.get("source", "My Vocab"), "days": result}


def load_vocab_local() -> Dict[str, Any]:
    if not VOCAB_PATH.exists():
        save_vocab_local(DEFAULT_DATA, make_backup=False)
        return DEFAULT_DATA
    try:
        data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
        ok, _, norm = validate_and_normalize_schema(data)
        return norm if ok else DEFAULT_DATA
    except Exception:
        return DEFAULT_DATA


def save_vocab_local(vocab: Dict[str, Any], make_backup: bool = True) -> None:
    if make_backup and VOCAB_PATH.exists():
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        (BACKUP_DIR / f"vocab_backup_{ts}.json").write_text(
            VOCAB_PATH.read_text(encoding="utf-8"), encoding="utf-8"
        )
    VOCAB_PATH.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")


def get_secret_or_env(key: str, default: str = "") -> str:
    if os.environ.get(key):
        return os.environ[key]
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def commit_to_github(vocab: Dict[str, Any], msg: str = "Update vocab.json") -> Tuple[bool, str]:
    token = get_secret_or_env("GITHUB_TOKEN")
    repo = get_secret_or_env("GITHUB_REPO")
    branch = get_secret_or_env("GITHUB_BRANCH", "main")
    file_path = get_secret_or_env("GITHUB_FILE_PATH", "data/vocab.json")
    if not token or not repo:
        return False, "GitHub 설정 없음"

    url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    sha = None
    r = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
    if r.status_code == 200:
        sha = r.json().get("sha")
    elif r.status_code != 404:
        return False, f"조회 실패 ({r.status_code})"

    content = base64.b64encode(json.dumps(vocab, ensure_ascii=False, indent=2).encode("utf-8")).decode("utf-8")
    payload = {"message": msg, "content": content, "branch": branch}
    if sha:
        payload["sha"] = sha
    put = requests.put(url, headers=headers, json=payload, timeout=10)
    return (True, "GitHub 반영 완료") if put.status_code in (200, 201) else (False, f"반영 실패 ({put.status_code})")


def toggle_flag(day: str, idx: int, field: str) -> None:
    vocab = st.session_state.vocab
    items = vocab.get("days", {}).get(day, [])
    if 0 <= idx < len(items):
        items[idx][field] = not bool(items[idx].get(field, False))
        save_vocab_local(vocab, make_backup=False)
        if has_github and st.session_state.get("auto_push", False):
            commit_to_github(vocab, f"Toggle {field}")


def mark_reviewed(day: str, idx: int) -> None:
    vocab = st.session_state.vocab
    items = vocab.get("days", {}).get(day, [])
    if 0 <= idx < len(items):
        items[idx]["reviewed"] = True
        save_vocab_local(vocab, make_backup=False)
        if has_github and st.session_state.get("auto_push", False):
            commit_to_github(vocab, f"Review ok {day} #{items[idx]['no']}")


def delete_word_item(day: str, idx: int) -> Tuple[bool, str]:
    vocab = st.session_state.vocab
    days = vocab.setdefault("days", {})
    items = days.get(day, [])
    if not (0 <= idx < len(items)):
        return False, "항목을 찾을 수 없습니다."

    removed = items[idx]
    save_vocab_local(vocab, make_backup=True)
    items.pop(idx)
    if not items:
        days.pop(day, None)
    save_vocab_local(vocab, make_backup=False)

    if has_github and st.session_state.get("auto_push", False):
        commit_to_github(vocab, f"Delete {day} {removed.get('word', '')}")
    return True, "삭제됨"


def update_word_item(
    old_day: str,
    old_idx: int,
    new_day_raw: str,
    new_no: int,
    new_word: str,
    new_meaning: str,
    important: bool,
    wrong: bool,
) -> Tuple[bool, str]:
    word = new_word.strip()
    meaning = new_meaning.strip()
    if not word or not meaning:
        return False, "단어와 뜻을 입력하세요."

    vocab = st.session_state.vocab
    days = vocab.setdefault("days", {})
    old_items = days.get(old_day, [])
    if not (0 <= old_idx < len(old_items)):
        return False, "항목을 찾을 수 없습니다."

    save_vocab_local(vocab, make_backup=True)
    old_items.pop(old_idx)
    if not old_items:
        days.pop(old_day, None)

    new_day = normalize_day_name(new_day_raw)
    days.setdefault(new_day, []).append(
        {
            "no": int(new_no),
            "word": word,
            "meaning": meaning,
            "important": bool(important),
            "wrong": bool(wrong),
            "reviewed": True,
        }
    )
    save_vocab_local(vocab, make_backup=False)

    if has_github and st.session_state.get("auto_push", False):
        commit_to_github(vocab, f"Edit {new_day} #{new_no}")
    return True, "저장됨"


if "vocab" not in st.session_state:
    st.session_state.vocab = load_vocab_local()

vocab = st.session_state.vocab
has_github = bool(get_secret_or_env("GITHUB_TOKEN") and get_secret_or_env("GITHUB_REPO"))
total_words = sum(len(v) for v in vocab.get("days", {}).values())
wrong_total = sum(1 for v in vocab.get("days", {}).values() for it in v if it.get("wrong"))
suspect_total = sum(
    1
    for v in vocab.get("days", {}).values()
    for it in v
    if (not it.get("reviewed")) and check_suspicious(it["word"], it["meaning"])
)

header_html = (
    '<div class="app-header">'
    '<div class="app-title">VOCA</div>'
    f'<div class="app-sub">{total_words}단어 · 오답 {wrong_total} · 의심 {suspect_total}</div>'
    "</div>"
)
st.markdown(header_html, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**저장소**")
    st.caption(vocab.get("source", "My Vocab"))
    if has_github:
        st.checkbox("자동 GitHub 커밋", value=False, key="auto_push")
        if st.button("지금 커밋", use_container_width=True):
            ok, res = commit_to_github(vocab, "Manual commit")
            st.toast(res)
    else:
        st.caption("로컬 저장 모드")


def persist_vocab(new_vocab: Dict[str, Any], backup: bool = True, msg: str = "Update vocab.json") -> None:
    save_vocab_local(new_vocab, make_backup=backup)
    st.session_state.vocab = new_vocab
    if has_github and st.session_state.get("auto_push", False):
        ok, res = commit_to_github(new_vocab, msg)
        st.toast(res)


def render_edit_popover(container: Any, d: str, idx: int, it: Dict[str, Any]) -> None:
    with container.popover("수정", use_container_width=True):
        with st.form(f"edit_form_{d}_{idx}"):
            ed_day = st.text_input("DAY", value=d)
            ed_no = st.number_input("번호", min_value=1, value=int(it["no"]), step=1)
            ed_word = st.text_input("영단어", value=it["word"])
            ed_meaning = st.text_input("뜻", value=it["meaning"])
            ed_imp = st.checkbox("중요", value=bool(it.get("important", False)))
            ed_wrg = st.checkbox("오답", value=bool(it.get("wrong", False)))
            if st.form_submit_button("저장", type="primary", use_container_width=True):
                ok, msg = update_word_item(d, idx, ed_day, int(ed_no), ed_word, ed_meaning, ed_imp, ed_wrg)
                if ok:
                    st.rerun()
                else:
                    st.error(msg)
        if st.button("삭제", key=f"del_{d}_{idx}", use_container_width=True):
            ok, msg = delete_word_item(d, idx)
            if ok:
                st.rerun()
            else:
                st.error(msg)


tab_study, tab_quiz, tab_manage = st.tabs(["단어장", "시험", "관리"])

with tab_study:
    days_list = list(vocab.get("days", {}).keys())
    if not days_list:
        st.info("단어가 없습니다.")
    else:
        c1, c2 = st.columns([1.2, 1.8])
        with c1:
            selected_day = st.selectbox("DAY", ["전체"] + days_list, label_visibility="collapsed")
        with c2:
            search_q = st.text_input("검색", placeholder="단어 또는 뜻 검색", label_visibility="collapsed")

        c3, c4 = st.columns(2)
        with c3:
            hide_mode = st.selectbox("가리기", ["모두 보기", "뜻 숨김", "단어 숨김"], label_visibility="collapsed")
        with c4:
            filter_flag = st.selectbox("필터", ["전체", "중요만", "오답만", "의심만"], label_visibility="collapsed")

        items_view = []
        for d in (days_list if selected_day == "전체" else [selected_day]):
            for idx, it in enumerate(vocab["days"].get(d, [])):
                reason = "" if it.get("reviewed") else check_suspicious(it["word"], it["meaning"])
                if filter_flag == "중요만" and not it.get("important"):
                    continue
                if filter_flag == "오답만" and not it.get("wrong"):
                    continue
                if filter_flag == "의심만" and not reason:
                    continue
                if search_q.strip():
                    q = search_q.strip().lower()
                    if q not in it["word"].lower() and q not in it["meaning"].lower():
                        continue
                items_view.append((d, idx, it, reason))

        for d, idx, it, reason in items_view:
            render_voca_card(d, it["no"], it["word"], it["meaning"], hide_mode, reason)

            b1, b2, b3 = st.columns(3)
            if reason:
                if b1.button("그대로", key=f"ok_{d}_{idx}", use_container_width=True):
                    mark_reviewed(d, idx)
                    st.rerun()
                render_edit_popover(b2, d, idx, it)
                star_label = "★ 중요" if it.get("important") else "☆ 중요"
                if b3.button(star_label, key=f"imp_{d}_{idx}", use_container_width=True):
                    toggle_flag(d, idx, "important")
                    st.rerun()
            else:
                star_label = "★ 중요" if it.get("important") else "☆ 중요"
                wrong_label = "✕ 오답" if it.get("wrong") else "○ 오답"
                if b1.button(star_label, key=f"imp_{d}_{idx}", use_container_width=True):
                    toggle_flag(d, idx, "important")
                    st.rerun()
                if b2.button(wrong_label, key=f"wrg_{d}_{idx}", use_container_width=True):
                    toggle_flag(d, idx, "wrong")
                    st.rerun()
                render_edit_popover(b3, d, idx, it)

with tab_quiz:
    days_list = list(vocab.get("days", {}).keys())
    all_df = vocab_to_dataframe(vocab)

    if all_df.empty:
        st.info("단어가 없습니다.")
    else:
        with st.expander("시험 설정", expanded="quiz_items" not in st.session_state):
            scope = st.selectbox("범위", ["단일 DAY", "복수 DAY", "전체", "오답만"])
            if scope == "단일 DAY":
                sel_days = [st.selectbox("DAY", days_list, key="q_day")]
            elif scope == "복수 DAY":
                sel_days = st.multiselect("DAY", days_list, default=days_list[:1], key="q_days")
            else:
                sel_days = days_list

            c1, c2 = st.columns(2)
            direction = c1.selectbox("방향", ["영→한", "한→영", "혼합"])
            q_type = c2.selectbox("유형", ["객관식", "주관식"])

            pool_df = all_df[all_df["wrong"]] if scope == "오답만" else all_df[all_df["day"].isin(sel_days)]
            max_q = max(1, len(pool_df))
            num_q = st.number_input("문항 수", min_value=1, max_value=max_q, value=min(10, max_q), step=1)

            if st.button("시작", type="primary", use_container_width=True):
                if pool_df.empty:
                    st.warning("대상 단어가 없습니다.")
                else:
                    sampled = pool_df.sample(n=min(int(num_q), len(pool_df))).to_dict("records")
                    words = all_df["word"].tolist()
                    meanings = all_df["meaning"].tolist()
                    quiz_items = []
                    for row in sampled:
                        mode = random.choice(["영→한", "한→영"]) if direction == "혼합" else direction
                        if mode == "영→한":
                            prompt, answer = row["word"], row["meaning"]
                            pool_opt = [m for m in meanings if m != answer]
                        else:
                            prompt, answer = row["meaning"], row["word"]
                            pool_opt = [w for w in words if w.lower() != answer.lower()]

                        opts = []
                        if q_type == "객관식":
                            opts = random.sample(pool_opt, k=min(3, len(pool_opt))) + [answer]
                            random.shuffle(opts)
                        quiz_items.append(
                            {
                                "day": row["day"],
                                "no": row["no"],
                                "word": row["word"],
                                "meaning": row["meaning"],
                                "mode": mode,
                                "prompt": prompt,
                                "answer": answer,
                                "options": opts,
                            }
                        )
                    st.session_state.quiz_items = quiz_items
                    st.session_state.quiz_type = q_type
                    st.rerun()

        if st.session_state.get("quiz_items"):
            items = st.session_state.quiz_items
            q_type = st.session_state.quiz_type

            with st.form("quiz_form"):
                answers = {}
                for i, it in enumerate(items, start=1):
                    render_quiz_card(i, it["day"], it["no"], it["mode"], it["prompt"])
                    if q_type == "객관식":
                        answers[i] = st.radio(f"q_{i}", it["options"], index=None, label_visibility="collapsed", key=f"a_{i}")
                    else:
                        answers[i] = st.text_input(f"q_{i}", placeholder="정답", label_visibility="collapsed", key=f"a_{i}")

                submitted = st.form_submit_button("채점", type="primary", use_container_width=True)

            if submitted:
                correct = 0
                wrong_keys = set()
                rows = []
                for i, it in enumerate(items, start=1):
                    u = str(answers[i] or "").strip()
                    g = str(it["answer"]).strip()
                    if it["mode"] == "영→한" and q_type == "주관식":
                        parts = [p.strip() for p in g.split(",") if p.strip()]
                        ok = bool(u) and any(u == p or (len(u) >= 2 and u in p) for p in parts)
                    else:
                        ok = u.lower() == g.lower()

                    if ok:
                        correct += 1
                    else:
                        wrong_keys.add((it["day"], it["no"], it["word"]))
                    rows.append({"문항": i, "DAY": it["day"], "단어": it["word"], "뜻": it["meaning"], "내 답": u, "결과": "O" if ok else "X"})

                st.metric("점수", f"{correct} / {len(items)}", f"{round(correct / len(items) * 100, 1)}%")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

                if wrong_keys:
                    for d, n, w in wrong_keys:
                        for it in vocab.get("days", {}).get(d, []):
                            if it["no"] == n and it["word"] == w:
                                it["wrong"] = True
                    persist_vocab(vocab, backup=False, msg="Save wrong words")

with tab_manage:
    source_name = st.text_input("단어장 이름", value=vocab.get("source", "Week 1 [수능 어원별 VOCA]"))
    fmt = st.radio("형식", ["JSON", "CSV"], horizontal=True)
    mode = st.radio("반영 방식", ["병합", "덮어쓰기"], horizontal=True)
    in_type = st.radio("입력", ["붙여넣기", "파일"], horizontal=True)

    raw = ""
    if in_type == "붙여넣기":
        raw = st.text_area("데이터", height=180, label_visibility="collapsed")
    else:
        up = st.file_uploader("파일", type=["json", "csv"], label_visibility="collapsed")
        if up is not None:
            raw = up.read().decode("utf-8-sig")

    if st.button("적용", type="primary", use_container_width=True):
        if not raw.strip():
            st.warning("내용이 비어 있습니다.")
        else:
            if fmt == "JSON":
                try:
                    ok, msg, incoming = validate_and_normalize_schema(json.loads(raw))
                except Exception as e:
                    ok, msg, incoming = False, str(e), {}
            else:
                ok, msg, incoming = csv_text_to_vocab(raw, source_name)

            if not ok:
                st.error(msg)
            else:
                final = merge_vocab(vocab, incoming) if mode == "병합" else incoming
                persist_vocab(final, backup=True, msg=f"Import {fmt} ({mode})")
                st.success("반영 완료")
                st.rerun()

    st.divider()
    base_df = vocab_to_dataframe(vocab).copy()
    base_df["word"] = base_df["word"].fillna("").astype(str)
    base_df["meaning"] = base_df["meaning"].fillna("").astype(str)
    base_df.insert(0, "삭제", False)

    edit_df = st.data_editor(
        base_df,
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            "삭제": st.column_config.CheckboxColumn("삭제", default=False),
            "day": "DAY",
            "no": st.column_config.NumberColumn("번호", min_value=1, step=1),
            "word": "영단어",
            "meaning": "뜻",
            "important": st.column_config.CheckboxColumn("중요"),
            "wrong": st.column_config.CheckboxColumn("오답"),
            "reviewed": st.column_config.CheckboxColumn("확인"),
        },
        key="manage_table_editor",
    )

    ecol1, ecol2 = st.columns(2)
    if ecol1.button("선택 삭제", use_container_width=True):
        del_mask = edit_df["삭제"].fillna(False).astype(bool)
        kept_df = edit_df[~del_mask].drop(columns=["삭제"])
        updated = dataframe_to_vocab(kept_df, source_name)
        ok, msg, norm = validate_and_normalize_schema(updated)
        if ok:
            persist_vocab(norm, backup=True, msg=f"Delete {int(del_mask.sum())} rows")
            st.success(f"{int(del_mask.sum())}개 삭제 완료")
            st.rerun()
        else:
            st.error(msg)

    if ecol2.button("편집 저장", type="primary", use_container_width=True):
        kept_df = edit_df.drop(columns=["삭제"], errors="ignore")
        updated = dataframe_to_vocab(kept_df, source_name)
        ok, msg, norm = validate_and_normalize_schema(updated)
        if ok:
            persist_vocab(norm, backup=True, msg="Edit vocab")
            st.success("저장 완료")
            st.rerun()
        else:
            st.error(msg)

    c1, c2 = st.columns(2)
    c1.download_button(
        "JSON 저장",
        data=json.dumps(vocab, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="vocab.json",
        mime="application/json",
        use_container_width=True,
    )
    csv_buf = io.StringIO()
    vocab_to_dataframe(vocab).to_csv(csv_buf, index=False, encoding="utf-8-sig")
    c2.download_button(
        "CSV 저장",
        data=csv_buf.getvalue().encode("utf-8-sig"),
        file_name="vocab.csv",
        mime="text/csv",
        use_container_width=True,
    )

    backups = sorted(BACKUP_DIR.glob("vocab_backup_*.json"), reverse=True)
    if backups:
        sel = st.selectbox("백업", [b.name for b in backups], label_visibility="collapsed")
        if st.button("백업 복원", use_container_width=True):
            restored = json.loads((BACKUP_DIR / sel).read_text(encoding="utf-8"))
            persist_vocab(restored, backup=True, msg=f"Restore {sel}")
            st.success("복원 완료")
            st.rerun()
