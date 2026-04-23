import streamlit as st
from openai import OpenAI
import json
import re
import os
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
# Support both local .env and Streamlit Cloud secrets
def _get_api_key() -> str:
    key = os.getenv("OPENROUTER_GEMINI_API_KEY", "")
    if not key:
        try:
            key = st.secrets["OPENROUTER_GEMINI_API_KEY"]
        except Exception:
            pass
    return key

OPENROUTER_API_KEY = _get_api_key()
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_ID = "google/gemini-3-flash-preview"
PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompt_template.txt")

NUM_QUESTIONS = 20
OPTION_LABELS = ["A", "B", "C", "D"]

TOPICS = {
    "C_LANGUAGE":  {"label": "💻 C Language"},
    "AUTOSAR":     {"label": "🚗 AUTOSAR"},
    "PROTOCOL":    {"label": "📡 Protocol"},
    "DIAGNOSTIC":  {"label": "🔧 Diagnostic"},
}

DIFFICULTIES = {
    "Easy":   {"label": "🟢 Easy",   "desc": "Câu hỏi cơ bản, phù hợp người mới bắt đầu."},
    "Medium": {"label": "🟡 Medium", "desc": "Câu hỏi trung cấp, yêu cầu hiểu biết vừa phải."},
    "Hard":   {"label": "🔴 Hard",   "desc": "Câu hỏi nâng cao, dành cho chuyên gia."},
}

SUBTOPICS = {
    "C_LANGUAGE": [
        "Pointers & Memory Layout",
        "Keywords: volatile, static, const, extern",
        "Bitwise Operations & Bit-masking",
        "Structs, Unions & Memory Alignment",
        "Preprocessor Macros & Conditional Compilation",
        "MISRA C Guidelines",
        "Build Process: Compilation & Linking",
        "Linker Scripts & Map Files",
        "Interrupt Service Routines (ISR) & Reentrancy",
        "Atomic Operations & Critical Sections",
        "Fixed-width Integer Types (stdint.h)",
        "AUTOSAR Memory Mapping & Compiler Abstraction",
    ],
    "AUTOSAR": [
        "Classic Platform Architecture Overview",
        "Adaptive Platform (AP AUTOSAR)",
        "BSW Layers (MCAL / ECU Abstraction / Services)",
        "Runtime Environment (RTE)",
        "Software Components (SWC) & Ports",
        "COM Stack (COM / PDU Router / CanIf / CanSM)",
        "AUTOSAR OS (Tasks, Alarms, Schedule Tables)",
        "Memory Stack (NvM / MemIf / Fee / Fls)",
        "Diagnostic Stack (DCM / DEM)",
        "ECU State Manager (EcuM) & Mode Management",
        "ECU Configuration & ARXML Methodology",
        "SchM & Inter-Runnable Variables (IRV)",
    ],
    "PROTOCOL": [
        "CAN Bus (Frame Structure, Arbitration, Error Handling)",
        "CAN FD (Flexible Data-Rate)",
        "LIN Protocol (Master/Slave, Schedule Table, Checksum)",
        "Automotive Ethernet & TCP/IP Stack",
        "SOME/IP (Service-Oriented Middleware over IP)",
        "DoIP (Diagnostics over IP)",
        "FlexRay (Static & Dynamic Segment, Cycle)",
        "SPI / I2C / UART (Embedded Serial Interfaces)",
        "AUTOSAR COM Stack (PDU / Signal / I-PDU)",
        "OSI Model in Automotive Context",
    ],
    "DIAGNOSTIC": [
        "UDS Overview & Session Management (0x10 / 0x11)",
        "Security Access Mechanism (0x27 Seed/Key)",
        "Read Data by Identifier (0x22) & Write (0x2E)",
        "DTC Structure, Severity & Fault Memory (0x19)",
        "Routine Control (0x31)",
        "Flash Programming & Bootloader Flow (0x34/0x36/0x37)",
        "Communication Control (0x28) & Tester Present (0x3E)",
        "Negative Response Codes (NRC) & Error Handling",
        "OBD-II (SAE J1979) & Mode $02-$09",
        "AUTOSAR DEM (Diagnostic Event Manager)",
        "AUTOSAR DCM (Diagnostic Communication Manager)",
        "KWP2000 (ISO 14230) vs UDS Comparison",
    ],
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_client():
    return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)


def load_prompts():
    """Parse prompt_template.txt into a dict keyed by [SECTION] name."""
    prompts = {}
    try:
        with open(PROMPT_FILE, "r", encoding="utf-8") as f:
            content = f.read()
        parts = re.split(r"\[(\w+)\]", content)
        for i in range(1, len(parts), 2):
            prompts[parts[i]] = parts[i + 1].strip()
    except Exception as e:
        st.error(f"Không đọc được prompt_template.txt: {e}")
    return prompts


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_available_models(api_key: str):
    """Fetch Gemini model list from OpenRouter."""
    try:
        headers = {"Authorization": f"Bearer {api_key}"}
        resp = requests.get(
            f"{OPENROUTER_BASE_URL}/models", headers=headers, timeout=15
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])
        # Only keep Google Gemini models
        gemini_models = [
            m for m in data
            if m.get("id", "").startswith("google/gemini")
        ]
        gemini_models = sorted(gemini_models, key=lambda m: m.get("id", ""))
        return [(m["id"], m.get("name", m["id"])) for m in gemini_models]
    except Exception:
        return [(DEFAULT_MODEL_ID, "Gemini 2.5 Flash Lite")]


def check_connection(model_id: str):
    client = get_client()
    try:
        client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=1,
        )
        return True, None
    except Exception as e:
        return False, str(e)


def fetch_questions(model_id: str, topic_key: str, difficulty: str, subtopics: list, prompts: dict):
    client = get_client()
    system_prompt = prompts.get(topic_key, "")
    topic_label = TOPICS[topic_key]["label"]
    subs_str = "\n".join(f"- {s}" for s in subtopics) if subtopics else ""
    subs_note = f"\nPhân bố câu hỏi đều trên các chủ đề sau:\n{subs_str}" if subs_str else ""
    diff_note = (
        "Câu hỏi nên đơn giản, kiến thức cơ bản, ít đánh lừa." if difficulty == "Easy"
        else "Câu hỏi nên có độ khó vừa phải, yêu cầu hiểu nguyên lý." if difficulty == "Medium"
        else "Câu hỏi nên phức tạp, đòi hỏi kiến thức chuyên sâu, có thể có đáp án gần đúng để thử thách."
    )
    user_msg = f"Hãy sinh 20 câu hỏi trắc nghiệm về {topic_label} ở mức độ {difficulty}. {diff_note}{subs_note}"
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=1.0,
    )
    text = response.choices[0].message.content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text.strip())


def reset_quiz():
    for i in range(NUM_QUESTIONS):
        st.session_state.pop(f"q_{i}", None)
    st.session_state.questions = None
    st.session_state.submitted = False
    st.session_state.final_answers = {}
    st.session_state.selected_topic = None
    st.session_state.selected_difficulty = None
    st.session_state.quiz_started = False


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _do_connection_check(model_id: str):
    """Run connection check and store result in session state."""
    ok, err = check_connection(model_id)
    st.session_state.connection_status = ok
    st.session_state.connection_error = err
    st.session_state.connection_checked = True
    st.session_state._last_checked_model = model_id


def render_sidebar():
    with st.sidebar:
        # ── Home button ─────────────────────────────────────────────────────
        if st.button("🏠 Home", use_container_width=True):
            reset_quiz()
            st.rerun()

        st.divider()
        st.markdown("## 🔌 Kết nối AI")

        # ── Model selector ──────────────────────────────────────────────────
        if "available_models" not in st.session_state:
            with st.spinner("Đang tải danh sách model..."):
                st.session_state.available_models = fetch_available_models(
                    OPENROUTER_API_KEY or ""
                )

        model_list = st.session_state.available_models
        model_ids = [m[0] for m in model_list]
        model_labels = {m[0]: f"{m[1]}  ({m[0]})" for m in model_list}

        default_idx = next(
            (i for i, mid in enumerate(model_ids) if DEFAULT_MODEL_ID in mid), 0
        )

        selected_idx = st.selectbox(
            "🤖 Chọn Model",
            options=range(len(model_ids)),
            format_func=lambda i: model_labels[model_ids[i]],
            index=default_idx,
            key="model_selectbox",
        )
        current_model = model_ids[selected_idx]
        st.session_state.selected_model = current_model

        st.divider()

        # ── Connection status ───────────────────────────────────────────────
        st.markdown("**Trạng thái kết nối**")

        # Init connection state
        if "connection_checked" not in st.session_state:
            st.session_state.connection_checked = False
            st.session_state.connection_status = None
            st.session_state.connection_error = None
            st.session_state._last_checked_model = None

        # Auto-check on first load OR when model changes
        needs_check = (
            not st.session_state.connection_checked
            or st.session_state._last_checked_model != current_model
        )
        if needs_check:
            with st.spinner("Đang kiểm tra kết nối..."):
                _do_connection_check(current_model)
            st.rerun()

        status = st.session_state.connection_status
        if status is True:
            st.success("🟢 Đã kết nối")
        elif status is False:
            st.error("🔴 Mất kết nối")
            if st.session_state.connection_error:
                st.caption(st.session_state.connection_error)
        else:
            st.info("⚪ Đang kiểm tra...")

        if st.button("🔄 Kiểm tra lại", use_container_width=True):
            with st.spinner("Đang kiểm tra..."):
                _do_connection_check(current_model)
            st.rerun()

        st.divider()
        st.caption("**Provider:** OpenRouter")
        st.caption(f"**Model:** `{current_model}`")


# ── Topic selection screen ────────────────────────────────────────────────────

def render_home():
    st.markdown("## 📚 Chọn chủ đề kiểm tra")
    st.markdown("Luồng: **Topic → Chủ đề con → Mức độ → Start**")
    st.markdown("")

    # ── Step 1: Topic ────────────────────────────────────────────────────────
    cols = st.columns(2)
    for idx, key in enumerate(list(TOPICS.keys())):
        with cols[idx % 2]:
            is_sel = st.session_state.get("selected_topic") == key
            if st.button(
                ("✅ " if is_sel else "") + TOPICS[key]["label"],
                use_container_width=True,
                key=f"topic_btn_{key}",
                type="primary" if is_sel else "secondary",
            ):
                if st.session_state.get("selected_topic") != key:
                    st.session_state.selected_difficulty = None
                st.session_state.selected_topic = key
                st.rerun()

    topic_key = st.session_state.get("selected_topic")
    if not topic_key:
        return

    # ── Step 2: Subtopics ────────────────────────────────────────────────────
    st.markdown("---")
    topic_label = TOPICS[topic_key]["label"]
    st.markdown(f"### {topic_label} — Chọn chủ đề con:")

    all_subs = SUBTOPICS[topic_key]
    sel_key = f"subtopics_{topic_key}"
    if sel_key not in st.session_state:
        st.session_state[sel_key] = set(all_subs)
    elif not isinstance(st.session_state[sel_key], set):
        st.session_state[sel_key] = set(st.session_state[sel_key])

    ca, cb = st.columns(2)
    with ca:
        if st.button("✅ Chọn tất cả", use_container_width=True, key="sel_all"):
            st.session_state[sel_key] = set(all_subs)
            st.rerun()
    with cb:
        if st.button("❌ Bỏ tất cả", use_container_width=True, key="desel_all"):
            st.session_state[sel_key] = set()
            st.rerun()

    # Button grid — 2 columns, toggle on click
    sub_cols = st.columns(2)
    for i, sub in enumerate(all_subs):
        is_sub_sel = sub in st.session_state[sel_key]
        with sub_cols[i % 2]:
            if st.button(
                ("✓ " if is_sub_sel else "") + sub,
                use_container_width=True,
                key=f"sub_btn_{topic_key}_{i}",
                type="primary" if is_sub_sel else "secondary",
            ):
                if is_sub_sel:
                    st.session_state[sel_key].discard(sub)
                else:
                    st.session_state[sel_key].add(sub)
                st.rerun()

    selected_subs = list(st.session_state[sel_key])

    if not selected_subs:
        st.warning("⚠️ Vui lòng chọn ít nhất 1 chủ đề.")
        return

    st.caption(f"✅ Đã chọn {len(selected_subs)}/{len(all_subs)} chủ đề")

    # ── Step 3: Difficulty ───────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### Chọn mức độ:")

    diff_cols = st.columns(3)
    for idx, (dkey, dval) in enumerate(DIFFICULTIES.items()):
        with diff_cols[idx]:
            is_diff = st.session_state.get("selected_difficulty") == dkey
            if st.button(
                dval["label"],
                use_container_width=True,
                key=f"diff_btn_{dkey}",
                type="primary" if is_diff else "secondary",
            ):
                st.session_state.selected_difficulty = dkey
                st.rerun()

    diff = st.session_state.get("selected_difficulty")
    if not diff:
        return

    diff_label = DIFFICULTIES[diff]["label"]
    st.info(f"{diff_label} — {DIFFICULTIES[diff]['desc']}")

    # ── Step 4: Start ────────────────────────────────────────────────────────
    sub_summary = (
        ", ".join(selected_subs[:2]) + (f" (+{len(selected_subs) - 2} nữa)" if len(selected_subs) > 2 else "")
        if len(selected_subs) < len(all_subs)
        else "Tất cả chủ đề"
    )
    st.markdown("")
    if st.button(
        f"🚀 Start — {topic_label} · {diff_label} · {sub_summary}",
        type="primary",
        use_container_width=True,
        key="start_btn",
    ):
        st.session_state.questions = None
        st.session_state.submitted = False
        st.session_state.final_answers = {}
        st.session_state.quiz_started = True
        st.rerun()


# ── Quiz loading ──────────────────────────────────────────────────────────────

def render_quiz_loading():
    topic_key  = st.session_state.selected_topic
    difficulty = st.session_state.get("selected_difficulty", "Medium")
    topic_label = TOPICS[topic_key]["label"]
    diff_label  = DIFFICULTIES[difficulty]["label"]
    prompts = load_prompts()

    with st.spinner(f"⏳ Đang tạo 20 câu hỏi **{topic_label}** [{diff_label}], vui lòng chờ..."):
        try:
            model_id = st.session_state.get("selected_model", DEFAULT_MODEL_ID)
            subtopics = list(st.session_state.get(f"subtopics_{topic_key}", set(SUBTOPICS.get(topic_key, []))))
            st.session_state.questions = fetch_questions(model_id, topic_key, difficulty, subtopics, prompts)
            st.rerun()
        except Exception as e:
            st.error(f"❌ Lỗi khi tạo câu hỏi: {e}")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Thử lại"):
                    st.rerun()
            with col2:
                if st.button("← Quay lại"):
                    st.session_state.quiz_started = False
                    st.rerun()


# ── Quiz screen ───────────────────────────────────────────────────────────────

def render_quiz():
    topic_key  = st.session_state.selected_topic
    difficulty = st.session_state.get("selected_difficulty", "Medium")
    topic_label = TOPICS[topic_key]["label"]
    diff_label  = DIFFICULTIES[difficulty]["label"]
    questions = st.session_state.questions

    st.markdown(f"### {topic_label} · {diff_label} — 20 câu hỏi")
    st.markdown("---")

    for i, q in enumerate(questions):
        st.markdown(f"**Câu {i + 1}/{NUM_QUESTIONS}:** {q['question']}")
        formatted_options = [f"{OPTION_LABELS[j]}. {q['options'][j]}" for j in range(4)]
        st.radio(
            label=f"Câu {i + 1}",
            options=formatted_options,
            key=f"q_{i}",
            label_visibility="collapsed",
            index=None,
        )
        st.markdown("---")

    answered = sum(
        1 for i in range(NUM_QUESTIONS)
        if st.session_state.get(f"q_{i}") is not None
    )
    st.caption(f"✏️ Đã trả lời: {answered}/{NUM_QUESTIONS} câu")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        if st.button("✅ Nộp bài", type="primary", use_container_width=True):
            if answered < NUM_QUESTIONS:
                st.warning(f"⚠️ Bạn còn {NUM_QUESTIONS - answered} câu chưa trả lời!")
            else:
                st.session_state.final_answers = {
                    i: st.session_state[f"q_{i}"][0] for i in range(NUM_QUESTIONS)
                }
                st.session_state.submitted = True
                st.rerun()
    with col2:
        if st.button("🔄 Bộ câu mới", use_container_width=True):
            for i in range(NUM_QUESTIONS):
                st.session_state.pop(f"q_{i}", None)
            st.session_state.questions = None
            st.session_state.submitted = False
            st.session_state.quiz_started = True
            st.rerun()
    with col3:
        if st.button("🏠 Home", use_container_width=True):
            reset_quiz()
            st.session_state.quiz_started = False
            st.rerun()


# ── Results screen ────────────────────────────────────────────────────────────

def render_results():
    topic_key  = st.session_state.selected_topic
    difficulty = st.session_state.get("selected_difficulty", "Medium")
    topic_label = TOPICS[topic_key]["label"]
    diff_label  = DIFFICULTIES[difficulty]["label"]
    questions = st.session_state.questions
    answers = st.session_state.final_answers

    score = sum(1 for i, q in enumerate(questions) if answers.get(i) == q["answer"])
    pct = score / NUM_QUESTIONS * 100

    st.markdown(f"## 🎯 Kết quả — {topic_label} · {diff_label}")
    st.markdown(f"### Bạn trả lời đúng **{score}/{NUM_QUESTIONS}** câu ({pct:.0f}%)")
    st.progress(score / NUM_QUESTIONS)

    if pct >= 80:
        st.success("🏆 Xuất sắc! Kiến thức của bạn rất tốt.")
    elif pct >= 60:
        st.warning("👍 Khá tốt! Hãy tiếp tục ôn luyện thêm.")
    else:
        st.error("📚 Cần ôn tập thêm nhé!")

    st.markdown("---")
    st.markdown("## 📝 Chi tiết từng câu")

    for i, q in enumerate(questions):
        user_ans = answers.get(i, "?")
        correct_ans = q["answer"]
        is_correct = user_ans == correct_ans
        icon = "✅" if is_correct else "❌"

        with st.expander(f"{icon} Câu {i + 1}: {q['question']}", expanded=False):
            for j, opt in enumerate(q["options"]):
                label = OPTION_LABELS[j]
                if label == correct_ans and label == user_ans:
                    st.markdown(f"🟢 **{label}. {opt}** ← Bạn chọn · Đúng")
                elif label == correct_ans:
                    st.markdown(f"🟢 **{label}. {opt}** ← Đáp án đúng")
                elif label == user_ans:
                    st.markdown(f"🔴 **{label}. {opt}** ← Bạn chọn · Sai")
                else:
                    st.markdown(f"⬜ {label}. {opt}")
            st.info(f"💡 **Giải thích:** {q['explanation']}")

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 Làm lại", type="primary", use_container_width=True):
            for i in range(NUM_QUESTIONS):
                st.session_state.pop(f"q_{i}", None)
            st.session_state.questions = None
            st.session_state.submitted = False
            st.session_state.quiz_started = True
            st.rerun()
    with col2:
        if st.button("⚙️ Đổi chủ đề/độ khó", use_container_width=True):
            for i in range(NUM_QUESTIONS):
                st.session_state.pop(f"q_{i}", None)
            st.session_state.questions = None
            st.session_state.submitted = False
            st.session_state.quiz_started = False
            st.rerun()
    with col3:
        if st.button("🏠 Home", use_container_width=True):
            reset_quiz()
            st.session_state.quiz_started = False
            st.rerun()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Automotive Quiz",
        page_icon="🚗",
        layout="centered",
    )

    render_sidebar()

    st.title("🚗 Automotive Knowledge Quiz")
    st.markdown("Ôn luyện kiến thức kỹ thuật ô tô với **20 câu hỏi** ngẫu nhiên mỗi lượt.")
    st.markdown("---")

    # Init session state
    if "selected_topic" not in st.session_state:
        st.session_state.selected_topic = None
    if "selected_difficulty" not in st.session_state:
        st.session_state.selected_difficulty = None
    if "quiz_started" not in st.session_state:
        st.session_state.quiz_started = False
    if "questions" not in st.session_state:
        st.session_state.questions = None
    if "submitted" not in st.session_state:
        st.session_state.submitted = False
    if "final_answers" not in st.session_state:
        st.session_state.final_answers = {}

    # Route
    topic  = st.session_state.selected_topic
    diff   = st.session_state.selected_difficulty
    started = st.session_state.quiz_started

    if not topic or not diff or not started:
        # Home: select topic + difficulty
        render_home()
    elif st.session_state.submitted:
        render_results()
    elif st.session_state.questions is None:
        render_quiz_loading()
    else:
        render_quiz()


if __name__ == "__main__":
    main()
