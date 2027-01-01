import base64
import csv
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

# ---------------------------------------------------------------------------
# 기본 설정 및 경로
# ---------------------------------------------------------------------------
st.set_page_config(page_title="영어 단어장 & 단어시험", page_icon="📘", layout="wide")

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
            {"no": 1, "word": "input", "meaning": "입력하다, 투입, 입력", "important": False, "wrong": False},
            {"no": 2, "word": "output", "meaning": "출력하다, 생산량, 산출", "important": False, "wrong": False},
            {"no": 3, "word": "import", "meaning": "수입하다, 들여오다", "important": True, "wrong": False},
        ],
        "DAY 02": [
            {"no": 1, "word": "export", "meaning": "수출하다, 내보내다", "important": False, "wrong": False},
            {"no": 2, "word": "transport", "meaning": "수송하다, 운송", "important": False, "wrong": False},
        ],
    },
}

# ---------------------------------------------------------------------------
# 유틸리티 함수: 정규화, 검증, 변환
# ---------------------------------------------------------------------------
def normalize_day_name(day_str: str) -> str:
    """'day 1', 'Day01', '1' 등을 'DAY 01' 형식으로 정규화"""
    s = str(day_str).strip()
    m = re.search(r"(\d+)", s)
    if m:
        return f"DAY {int(m.group(1)):02d}"
    return s.upper()


def validate_and_normalize_schema(data: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
    """JSON 스키마 검증 및 필드 정규화"""
    if not isinstance(data, dict):
        return False, "최상위 구조는 JSON 객체(dict)여야 합니다.", {}
    if "days" not in data or not isinstance(data["days"], dict):
        return False, "'days' 키가 없거나 객체(dict) 형식이 아닙니다.", {}

    source = str(data.get("source", "My Vocab")).strip() or "My Vocab"
    normalized_days: Dict[str, List[Dict[str, Any]]] = {}

    for raw_day, items in data["days"].items():
        if not isinstance(items, list):
            return False, f"'{raw_day}'의 값은 리스트(list)여야 합니다.", {}
        day_key = normalize_day_name(raw_day)
        normalized_days.setdefault(day_key, [])

        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                return False, f"{raw_day}의 {idx}번째 항목이 객체가 아닙니다.", {}
            word = str(item.get("word", "")).strip()
            meaning = str(item.get("meaning", "")).strip()
            if not word or not meaning:
                return False, f"{raw_day}의 {idx}번째 항목에 'word' 또는 'meaning'이 비어 있습니다.", {}
            try:
                no = int(item.get("no", idx))
            except ValueError:
                no = idx

            normalized_days[day_key].append(
                {
                    "no": no,
                    "word": word,
                    "meaning": meaning,
                    "important": bool(item.get("important", False)),
                    "wrong": bool(item.get("wrong", False)),
                }
            )

    # DAY 정렬 및 DAY 내부 번호 정렬
    sorted_days = {}
    for k in sorted(normalized_days.keys()):
        sorted_days[k] = sorted(normalized_days[k], key=lambda x: (x["no"], x["word"].lower()))

    return True, "검증 완료", {"source": source, "days": sorted_days}


def vocab_to_dataframe(vocab: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for day, items in vocab.get("days", {}).items():
        for item in items:
            rows.append(
                {
                    "day": day,
                    "no": int(item.get("no", 1)),
                    "word": item.get("word", ""),
                    "meaning": item.get("meaning", ""),
                    "important": bool(item.get("important", False)),
                    "wrong": bool(item.get("wrong", False)),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["day", "no", "word", "meaning", "important", "wrong"])
    return pd.DataFrame(rows)


def dataframe_to_vocab(df: pd.DataFrame, source: str) -> Dict[str, Any]:
    days: Dict[str, List[Dict[str, Any]]] = {}
    for _, row in df.iterrows():
        word = str(row.get("word", "")).strip()
        meaning = str(row.get("meaning", "")).strip()
        if not word or not meaning:
            continue
        day_key = normalize_day_name(row.get("day", "DAY 01"))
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
            }
        )
    for k in days:
        days[k] = sorted(days[k], key=lambda x: (x["no"], x["word"].lower()))
    return {"source": source, "days": dict(sorted(days.items()))}


def csv_text_to_vocab(csv_text: str, source: str) -> Tuple[bool, str, Dict[str, Any]]:
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as e:
        return False, f"CSV 파싱 오류: {e}", {}

    df.columns = [c.strip().lower() for c in df.columns]
    required = {"day", "no", "word", "meaning"}
    if not required.issubset(set(df.columns)):
        return False, f"CSV에는 최소 {sorted(required)} 컬럼이 필요합니다. 현재 컬럼: {list(df.columns)}", {}

    vocab = dataframe_to_vocab(df, source)
    return validate_and_normalize_schema(vocab)


def merge_vocab(base: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """DAY 내에서 word(소문자 기준) 또는 no가 같으면 업데이트, 없으면 추가"""
    result = {"source": incoming.get("source") or base.get("source", "My Vocab"), "days": {}}
    all_days = sorted(set(base.get("days", {}).keys()) | set(incoming.get("days", {}).keys()))

    for day in all_days:
        base_items = list(base.get("days", {}).get(day, []))
        in_items = list(incoming.get("days", {}).get(day, []))

        by_word = {it["word"].lower(): idx for idx, it in enumerate(base_items)}
        by_no = {it["no"]: idx for idx, it in enumerate(base_items)}

        for new_it in in_items:
            w_key = new_it["word"].lower()
            if w_key in by_word:
                idx = by_word[w_key]
                base_items[idx].update(
                    {
                        "no": new_it["no"],
                        "word": new_it["word"],
                        "meaning": new_it["meaning"],
                        "important": new_it.get("important", base_items[idx].get("important", False)),
                        "wrong": new_it.get("wrong", base_items[idx].get("wrong", False)),
                    }
                )
            elif new_it["no"] in by_no:
                idx = by_no[new_it["no"]]
                base_items[idx].update(
                    {
                        "word": new_it["word"],
                        "meaning": new_it["meaning"],
                        "important": new_it.get("important", base_items[idx].get("important", False)),
                        "wrong": new_it.get("wrong", base_items[idx].get("wrong", False)),
                    }
                )
            else:
                base_items.append(new_it)
                by_word[w_key] = len(base_items) - 1
                by_no[new_it["no"]] = len(base_items) - 1

        result["days"][day] = sorted(base_items, key=lambda x: (x["no"], x["word"].lower()))
    return result


# ---------------------------------------------------------------------------
# 파일 저장/백업 & GitHub API 연동
# ---------------------------------------------------------------------------
def load_vocab_local() -> Dict[str, Any]:
    if not VOCAB_PATH.exists():
        save_vocab_local(DEFAULT_DATA, make_backup=False)
        return DEFAULT_DATA
    try:
        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        ok, _, norm = validate_and_normalize_schema(data)
        return norm if ok else DEFAULT_DATA
    except Exception:
        return DEFAULT_DATA


def create_backup(vocab: Dict[str, Any]) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"vocab_backup_{ts}.json"
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    return backup_path


def save_vocab_local(vocab: Dict[str, Any], make_backup: bool = True) -> None:
    if make_backup and VOCAB_PATH.exists():
        create_backup(load_vocab_local())
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def get_secret_or_env(key: str, default: str = "") -> str:
    if key in os.environ and os.environ[key]:
        return os.environ[key]
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


def commit_to_github(vocab: Dict[str, Any], commit_message: str = "Update vocab.json via Streamlit") -> Tuple[bool, str]:
    token = get_secret_or_env("GITHUB_TOKEN")
    repo = get_secret_or_env("GITHUB_REPO")  # 예: "username/vocab-trainer"
    branch = get_secret_or_env("GITHUB_BRANCH", "main")
    file_path = get_secret_or_env("GITHUB_FILE_PATH", "data/vocab.json")

    if not token or not repo:
        return False, "GITHUB_TOKEN 또는 GITHUB_REPO가 설정되지 않았습니다."

    url = f"https://api.github.com/repos/{repo}/contents/{file_path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    sha = None
    get_resp = requests.get(url, headers=headers, params={"ref": branch}, timeout=10)
    if get_resp.status_code == 200:
        sha = get_resp.json().get("sha")
    elif get_resp.status_code != 404:
        return False, f"GitHub 조회 실패 ({get_resp.status_code}): {get_resp.text}"

    content_str = json.dumps(vocab, ensure_ascii=False, indent=2)
    payload = {
        "message": commit_message,
        "content": base64.b64encode(content_str.encode("utf-8")).decode("utf-8"),
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha

    put_resp = requests.put(url, headers=headers, json=payload, timeout=10)
    if put_resp.status_code in (200, 201):
        return True, f"GitHub ({repo}@{branch})에 커밋되었습니다."
    return False, f"GitHub 커밋 실패 ({put_resp.status_code}): {put_resp.text}"


# ---------------------------------------------------------------------------
# 세션 상태 초기화
# ---------------------------------------------------------------------------
if "vocab" not in st.session_state:
    st.session_state.vocab = load_vocab_local()

vocab = st.session_state.vocab

st.title("📘 영어 단어장 & 단어시험")
st.caption(f"현재 단어장: **{vocab.get('source', 'My Vocab')}** | 총 {sum(len(v) for v in vocab.get('days', {}).values())}단어")

# GitHub 연동 상태 배지
has_github = bool(get_secret_or_env("GITHUB_TOKEN") and get_secret_or_env("GITHUB_REPO"))
with st.sidebar:
    st.subheader("저장소 상태")
    if has_github:
        st.success(f"GitHub 연동됨: `{get_secret_or_env('GITHUB_REPO')}`")
        auto_push = st.checkbox("변경 시 GitHub 자동 커밋", value=False)
    else:
        st.info("로컬/다운로드 모드\n(GITHUB_TOKEN 미설정)")
        auto_push = False

    def persist_vocab(new_vocab: Dict[str, Any], backup: bool = True, msg: str = "Update vocab.json"):
        save_vocab_local(new_vocab, make_backup=backup)
        st.session_state.vocab = new_vocab
        if has_github and auto_push:
            ok, res = commit_to_github(new_vocab, commit_message=msg)
            if ok:
                st.toast(res, icon="✅")
            else:
                st.error(res)

# ---------------------------------------------------------------------------
# 메인 탭 구성
# ---------------------------------------------------------------------------
tab_study, tab_quiz, tab_manage = st.tabs(["📖 단어장", "📝 단어시험", "⚙️ 데이터 입력·관리"])

# ===========================================================================
# TAB 1: 단어장
# ===========================================================================
with tab_study:
    days_list = list(vocab.get("days", {}).keys())
    if not days_list:
        st.warning("저장된 단어가 없습니다. '데이터 입력·관리' 탭에서 단어를 추가해주세요.")
    else:
        col1, col2, col3, col4 = st.columns([2, 2, 1.5, 1.5])
        with col1:
            selected_day = st.selectbox("DAY 선택", ["전체"] + days_list)
        with col2:
            search_q = st.text_input("검색 (영단어/뜻)", placeholder="예: import, 수입")
        with col3:
            hide_mode = st.radio("가리기", ["모두 보기", "뜻 숨김", "단어 숨김"], horizontal=True)
        with col4:
            filter_flag = st.selectbox("필터", ["전체", "중요(⭐)만", "오답(❌)만"])

        df = vocab_to_dataframe(vocab)
        if selected_day != "전체":
            df = df[df["day"] == selected_day]
        if search_q.strip():
            q = search_q.strip().lower()
            df = df[df["word"].str.lower().str.contains(q) | df["meaning"].str.lower().str.contains(q)]
        if filter_flag == "중요(⭐)만":
            df = df[df["important"]]
        elif filter_flag == "오답(❌)만":
            df = df[df["wrong"]]

        st.write(f"표시 중: **{len(df)}개** (체크박스 수정 후 하단 '표시 상태 저장'을 누르면 반영됩니다.)")

        display_df = df.copy()
        if hide_mode == "뜻 숨김":
            display_df["meaning"] = "••••••••"
        elif hide_mode == "단어 숨김":
            display_df["word"] = "••••••••"

        edited_study = st.data_editor(
            display_df,
            hide_index=True,
            use_container_width=True,
            disabled=["day", "no", "word", "meaning"],
            column_config={
                "day": "DAY",
                "no": "번호",
                "word": "영단어",
                "meaning": "뜻",
                "important": st.column_config.CheckboxColumn("⭐ 중요"),
                "wrong": st.column_config.CheckboxColumn("❌ 오답"),
            },
            key="study_editor",
        )

        if st.button("표시 상태(중요/오답) 저장", type="primary"):
            full_df = vocab_to_dataframe(vocab)
            for _, row in edited_study.iterrows():
                mask = (full_df["day"] == row["day"]) & (full_df["no"] == row["no"])
                full_df.loc[mask, "important"] = bool(row["important"])
                full_df.loc[mask, "wrong"] = bool(row["wrong"])
            new_vocab = dataframe_to_vocab(full_df, vocab.get("source", "My Vocab"))
            persist_vocab(new_vocab, backup=False, msg="Update important/wrong flags")
            st.success("저장되었습니다.")
            st.rerun()

# ===========================================================================
# TAB 2: 단어시험
# ===========================================================================
with tab_quiz:
    days_list = list(vocab.get("days", {}).keys())
    all_df = vocab_to_dataframe(vocab)

    if all_df.empty:
        st.warning("시험을 볼 단어가 없습니다.")
    else:
        with st.expander("시험 설정", expanded="quiz_items" not in st.session_state):
            c1, c2, c3 = st.columns(3)
            with c1:
                scope_mode = st.radio("시험 범위", ["단일 DAY", "복수 DAY", "전체", "오답(❌)만 재시험"])
                if scope_mode == "단일 DAY":
                    sel_days = [st.selectbox("DAY 선택", days_list, key="quiz_single_day")]
                elif scope_mode == "복수 DAY":
                    sel_days = st.multiselect("DAY 선택", days_list, default=days_list[:1], key="quiz_multi_day")
                else:
                    sel_days = days_list

            with c2:
                direction = st.selectbox("출제 방향", ["영→한", "한→영", "혼합"])
                q_type = st.selectbox("문제 유형", ["객관식 (4지선다)", "주관식"])

            with c3:
                pool_df = all_df[all_df["day"].isin(sel_days)] if scope_mode != "오답(❌)만 재시험" else all_df[all_df["wrong"]]
                max_q = max(1, len(pool_df))
                num_q = st.number_input("문제 수", min_value=1, max_value=max_q, value=min(10, max_q), step=1)

            if st.button("시험 시작", type="primary"):
                if len(pool_df) == 0:
                    st.error("선택한 범위에 단어가 없습니다.")
                else:
                    sampled = pool_df.sample(n=min(int(num_q), len(pool_df))).to_dict("records")
                    quiz_items = []
                    all_words = all_df["word"].tolist()
                    all_meanings = all_df["meaning"].tolist()

                    for row in sampled:
                        mode = direction
                        if mode == "혼합":
                            mode = random.choice(["영→한", "한→영"])

                        if mode == "영→한":
                            prompt = row["word"]
                            answer = row["meaning"]
                            distractor_pool = [m for m in all_meanings if m != answer]
                        else:
                            prompt = row["meaning"]
                            answer = row["word"]
                            distractor_pool = [w for w in all_words if w.lower() != answer.lower()]

                        options = []
                        if q_type == "객관식 (4지선다)":
                            distractors = random.sample(distractor_pool, k=min(3, len(distractor_pool)))
                            options = distractors + [answer]
                            random.shuffle(options)

                        quiz_items.append(
                            {
                                "day": row["day"],
                                "no": row["no"],
                                "word": row["word"],
                                "meaning": row["meaning"],
                                "mode": mode,
                                "prompt": prompt,
                                "answer": answer,
                                "options": options,
                            }
                        )
                    st.session_state.quiz_items = quiz_items
                    st.session_state.quiz_type = q_type
                    st.session_state.quiz_submitted = False
                    st.rerun()

        if "quiz_items" in st.session_state and st.session_state.quiz_items:
            st.divider()
            items = st.session_state.quiz_items
            current_q_type = st.session_state.quiz_type

            with st.form("quiz_form"):
                user_answers = {}
                for idx, it in enumerate(items, start=1):
                    st.markdown(f"**Q{idx}.** `[{it['day']} #{it['no']}]` ({it['mode']}) — **{it['prompt']}**")
                    if current_q_type == "객관식 (4지선다)":
                        user_answers[idx] = st.radio(
                            f"q_{idx}", it["options"], index=None, label_visibility="collapsed", key=f"ans_{idx}"
                        )
                    else:
                        user_answers[idx] = st.text_input(
                            f"q_{idx}", placeholder="정답 입력", label_visibility="collapsed", key=f"ans_{idx}"
                        )
                submitted = st.form_submit_button("채점하기", type="primary")

            if submitted:
                st.session_state.quiz_submitted = True
                results = []
                correct_count = 0
                wrong_keys = set()

                for idx, it in enumerate(items, start=1):
                    u_ans = str(user_answers[idx] or "").strip()
                    gold = str(it["answer"]).strip()

                    if it["mode"] == "영→한" and current_q_type == "주관식":
                        # 쉼표로 구분된 뜻 중 하나라도 포함되면 정답 처리
                        gold_parts = [p.strip() for p in gold.split(",") if p.strip()]
                        is_ok = bool(u_ans) and any(u_ans == p or (len(u_ans) >= 2 and u_ans in p) for p in gold_parts)
                    else:
                        is_ok = u_ans.lower() == gold.lower()

                    if is_ok:
                        correct_count += 1
                    else:
                        wrong_keys.add((it["day"], it["no"]))

                    results.append(
                        {
                            "번호": idx,
                            "DAY": it["day"],
                            "영단어": it["word"],
                            "뜻": it["meaning"],
                            "내 답": u_ans,
                            "결과": "✅ 정답" if is_ok else "❌ 오답",
                        }
                    )

                score = round((correct_count / len(items)) * 100, 1)
                st.subheader(f"채점 결과: {correct_count} / {len(items)} ({score}점)")
                st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)

                # 오답 자동 기록
                if wrong_keys:
                    full_df = vocab_to_dataframe(vocab)
                    for d, n in wrong_keys:
                        full_df.loc[(full_df["day"] == d) & (full_df["no"] == n), "wrong"] = True
                    new_vocab = dataframe_to_vocab(full_df, vocab.get("source", "My Vocab"))
                    persist_vocab(new_vocab, backup=False, msg="Save quiz wrong words")
                    st.info(f"오답 {len(wrong_keys)}개가 오답 노트(❌)에 자동 저장되었습니다.")

# ===========================================================================
# TAB 3: 데이터 입력·관리
# ===========================================================================
with tab_manage:
    st.subheader("1. JSON / CSV 데이터 가져오기")
    source_name = st.text_input("단어장 이름 (source)", value=vocab.get("source", "Week 1 [수능 어원별 VOCA]"))

    in_mode = st.radio("입력 방식", ["텍스트 붙여넣기", "파일 업로드"], horizontal=True)
    fmt = st.radio("데이터 형식", ["JSON", "CSV"], horizontal=True)
    merge_mode = st.radio("적용 방식", ["병합 (중복 단어/번호 업데이트·추가)", "덮어쓰기 (기존 데이터 교체)"], horizontal=True)

    raw_text = ""
    if in_mode == "텍스트 붙여넣기":
        placeholder = (
            '{\n  "source": "Week 1 [수능 어원별 VOCA]",\n  "days": {\n    "DAY 01": [\n      {"no": 1, "word": "input", "meaning": "입력하다, 투입, 입력"}\n    ]\n  }\n}'
            if fmt == "JSON"
            else "day,no,word,meaning\nDAY 01,1,input,입력하다, 투입, 입력"
        )
        raw_text = st.text_area("외부 AI가 정리한 데이터 붙여넣기", height=220, placeholder=placeholder)
    else:
        up = st.file_uploader("JSON 또는 CSV 파일 선택", type=["json", "csv"])
        if up is not None:
            raw_text = up.read().decode("utf-8-sig")

    if st.button("검증 및 적용", type="primary"):
        if not raw_text.strip():
            st.warning("데이터를 입력해주세요.")
        else:
            if fmt == "JSON":
                try:
                    parsed = json.loads(raw_text)
                    ok, msg, incoming = validate_and_normalize_schema(parsed)
                except Exception as e:
                    ok, msg, incoming = False, f"JSON 파싱 오류: {e}", {}
            else:
                ok, msg, incoming = csv_text_to_vocab(raw_text, source_name)

            if not ok:
                st.error(f"검증 실패: {msg}")
            else:
                final_vocab = merge_vocab(vocab, incoming) if merge_mode.startswith("병합") else incoming
                persist_vocab(final_vocab, backup=True, msg=f"Import {fmt} ({merge_mode[:2]})")
                st.success("자동 백업 후 데이터가 성공적으로 반영되었습니다!")
                st.rerun()

    st.divider()
    st.subheader("2. 직접 수정 / 행 추가·삭제")
    edit_df = st.data_editor(
        vocab_to_dataframe(vocab),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="manage_editor",
    )
    if st.button("수정 내용 저장"):
        updated = dataframe_to_vocab(edit_df, source_name)
        ok, msg, norm = validate_and_normalize_schema(updated)
        if ok:
            persist_vocab(norm, backup=True, msg="Manual edit via data_editor")
            st.success("저장 완료 (이전 버전은 data/backups/에 백업됨)")
            st.rerun()
        else:
            st.error(msg)

    st.divider()
    st.subheader("3. 다운로드 & GitHub 수동 커밋 & 백업 복원")
    dcol1, dcol2, dcol3 = st.columns(3)
    with dcol1:
        json_bytes = json.dumps(vocab, ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button("JSON 다운로드", data=json_bytes, file_name="vocab.json", mime="application/json")
    with dcol2:
        csv_buf = io.StringIO()
        vocab_to_dataframe(vocab).to_csv(csv_buf, index=False, encoding="utf-8-sig")
        st.download_button("CSV 다운로드", data=csv_buf.getvalue().encode("utf-8-sig"), file_name="vocab.csv", mime="text/csv")
    with dcol3:
        if has_github:
            if st.button("지금 GitHub에 커밋하기"):
                ok, res = commit_to_github(vocab, commit_message="Manual commit from Streamlit")
                st.success(res) if ok else st.error(res)
        else:
            st.caption("GitHub 커밋을 쓰려면 환경변수 또는 Secrets에 GITHUB_TOKEN, GITHUB_REPO를 설정하세요.")

    backups = sorted(BACKUP_DIR.glob("vocab_backup_*.json"), reverse=True)
    if backups:
        sel_backup = st.selectbox("백업 파일 복원", [b.name for b in backups])
        if st.button("선택한 백업으로 복원"):
            with open(BACKUP_DIR / sel_backup, "r", encoding="utf-8") as f:
                restored = json.load(f)
            persist_vocab(restored, backup=True, msg=f"Restore backup {sel_backup}")
            st.success(f"{sel_backup} 버전으로 복원되었습니다.")
            st.rerun()
