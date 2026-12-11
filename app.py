# Streamlit Cloud ships an old SQLite; Chroma needs a newer one.
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except Exception:
    pass

import streamlit as st
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_groq import ChatGroq as _GroqLLM
from groq import Groq as GroqClient
import os
import json
import tempfile
import shutil
from gtts import gTTS
import io
import urllib.parse
from streamlit_mic_recorder import mic_recorder
from pptx import Presentation
import re
import streamlit.components.v1 as components
import base64
import auth
import theme

# PDF Generation Imports (Fixes SimpleDocTemplate NameError)
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader

# --- DEFAULT CONFIGURATION ---
# Paste your Groq API key here to avoid having to type it in every single session:
DEFAULT_API_KEY = ""

# Groq retired llama-3.3-70b-versatile for free accounts. Change the model here,
# or add GROQ_MODEL = "..." in the Streamlit Secrets, without touching the code.
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"

# --- DIRECTORIES ---
os.makedirs("textbooks", exist_ok=True)
os.makedirs("curriculums", exist_ok=True)
CHROMA_DIR = "./chroma_db"
INDEX_FILE = "./chroma_db/indexed_files.json"
google_drive_link = "https://drive.google.com/drive/folders/1FQfoI42BOoOsUHWbhYk2BwygHig0ur-R?usp=sharing"

theme.setup_page("Nua Scholar")


# --- PDF GENERATION HELPERS ---
_PDF_CHARS = {
    "\u2192": "->", "\u2190": "<-", "\u2248": "~", "\u2264": "<=", "\u2265": ">=",
    "\u2260": "!=", "\u0394": "Delta ", "\u03bb": "lambda", "\u03c0": "pi", "\u03bc": "u",
    "\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b8": "theta", "\u03c1": "rho",
    "\u03c9": "omega", "\u03a9": "Ohm", "\u2212": "-", "\u2011": "-", "\u00b7": "-",
    "\u2713": "(yes)", "\u2717": "(no)", "\u2022": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00a0": " ",
    "\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
    "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9",
}


def _clean_inline(text):
    """Turn markdown inside one line into clean PDF markup (no stray * # ` | symbols)."""
    t = re.sub(r"<br\s*/?>", " ", str(text), flags=re.I)
    for k, v in _PDF_CHARS.items():
        t = t.replace(k, v)
    t = re.sub(r"\\[()\[\]]", "", t)  # LaTeX brackets
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\*\*\*(.+?)\*\*\*", r"<b><i>\1</i></b>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"__(.+?)__", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    return t.replace("**", "").replace("`", "")


def _P(text, style, **kw):
    try:
        return Paragraph(_clean_inline(text), style, **kw)
    except Exception:
        return Paragraph(re.sub(r"<[^>]+>", "", _clean_inline(text)), style, **kw)


def _safe_para(line, style):
    return _P(line, style)


def markdown_to_flowables(text, styles):
    """Convert the AI's markdown (headings, bullets, tables, bold) to clean PDF content."""
    body = styles["Normal"]
    out, lines, i = [], str(text).split("\n"), 0
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        i += 1
        if not s:
            continue
        if re.fullmatch(r"[-*_=]{3,}", s):
            out.append(HRFlowable(width="100%", color=colors.lightgrey, spaceBefore=4, spaceAfter=6))
            continue
        if s.startswith("|") and s.count("|") >= 2:
            rows = [s]
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            data = []
            for r in rows:
                cells = [c.strip() for c in r.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                    continue
                data.append(cells)
            if data:
                n = max(len(r) for r in data)
                data = [[_P(c, body) for c in r + [""] * (n - len(r))] for r in data]
                t = Table(data, repeatRows=1, hAlign="LEFT")
                t.setStyle(TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eee6d6")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                out += [t, Spacer(1, 8)]
            continue
        m = re.match(r"^(#{1,6})\s*(.*?)\s*#*$", s)
        if m:
            out.append(_P(m.group(2), styles["Heading2" if len(m.group(1)) <= 2 else "Heading3"]))
            continue
        m = re.match(r"^(\s*)[-*\u2022]\s+(.*)$", raw)
        if m:
            ind = min(len(m.group(1)) // 2, 3) * 14
            st_ = ParagraphStyle("bul", parent=body, leftIndent=16 + ind, bulletIndent=4 + ind)
            out.append(_P(m.group(2), st_, bulletText="\u2022"))
            continue
        m = re.match(r"^\s*(\d+)[.)]\s+(.*)$", raw)
        if m:
            st_ = ParagraphStyle("num", parent=body, leftIndent=20, bulletIndent=2)
            out.append(_P(m.group(2), st_, bulletText=m.group(1) + "."))
            continue
        m = re.match(r"^>\s?(.*)$", s)
        if m:
            st_ = ParagraphStyle("quo", parent=body, leftIndent=14, textColor=colors.HexColor("#555555"))
            out.append(_P(m.group(1), st_))
            continue
        out.append(_P(s, body))
        out.append(Spacer(1, 4))
    return out


def generate_pdf(content, filename):
    """Standard PDF generator for transcripts (Text only)"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("Nua Scholar", styles["Title"]))
    story.append(Spacer(1, 12))

    story.extend(markdown_to_flowables(content, styles))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def generate_pdf_from_messages(messages, course_name):
    """Advanced PDF generator to parse chat history and fetch images"""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    title = (
        f"Lecture Discussion: {course_name}" if course_name else "Lecture Discussion"
    )
    story.append(_safe_para(title, styles["Title"]))
    story.append(Spacer(1, 12))

    for msg in messages:
        role = "Professor" if msg["role"] == "assistant" else "Student"
        story.append(Paragraph(f"<b>{role}:</b>", styles["Heading3"]))

        story.extend(markdown_to_flowables(msg["content"], styles))

        if msg.get("image_url"):
            try:
                url = msg["image_url"]
                if url.startswith("//"):
                    url = "https:" + url

                headers = {"User-Agent": "NuaScholar/1.0 (educational-tool)"}
                img_response = requests.get(url, headers=headers, timeout=10)

                if img_response.status_code == 200:
                    img_data = io.BytesIO(img_response.content)

                    img_reader = ImageReader(img_data)
                    iw, ih = img_reader.getSize()

                    max_width = 400
                    max_height = 380
                    scale = min(max_width / float(iw), max_height / float(ih), 1.0)
                    new_width = iw * scale
                    new_height = ih * scale

                    img_data.seek(0)
                    img = RLImage(img_data, width=new_width, height=new_height)
                    img.hAlign = "CENTER"

                    story.append(Spacer(1, 6))
                    story.append(img)

                    if msg.get("image_caption"):
                        story.append(
                            _safe_para(
                                f"Fig: {msg['image_caption']}",
                                styles["Normal"],
                            )
                        )
                else:
                    story.append(
                        Paragraph(
                            f"<i>[Image download failed. Server returned status code: {img_response.status_code}]</i>",
                            styles["Normal"],
                        )
                    )
            except Exception as e:
                story.append(
                    Paragraph(
                        f"<i>[Image failed to load in PDF: {str(e)}]</i>",
                        styles["Normal"],
                    )
                )

        story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# --- GROQ LLM CLIENT (drop-in wrapper; keeps .invoke() interface used throughout app) ---
def _md(text):
    """AI answers sometimes contain <br> tags (mostly inside tables); show them as separators."""
    return re.sub(r"<br\s*/?>", " · ", str(text), flags=re.I)


def _clip(text, n):
    text = str(text)
    return text if len(text) <= n else text[:n] + " ...[shortened]"


class ChatGoogleGenerativeAI:
    """Groq-backed LLM. Keeps this class name to avoid changing every call site.
    Groq's free tier allows about 8,000 tokens per minute, so requests are kept small."""

    def __init__(self, model, google_api_key):
        self._llm = _GroqLLM(
            model=GROQ_MODEL, api_key=google_api_key, max_tokens=2500
        )

    def _shrink(self, messages, system_chars, other_chars):
        out = []
        for idx, m in enumerate(messages):
            limit = system_chars if idx == 0 else other_chars
            out.append(type(m)(content=_clip(m.content, limit)))
        return out

    def invoke(self, input_data):
        if isinstance(input_data, str):
            msgs = [HumanMessage(content=_clip(input_data, 9000))]
        else:
            msgs = self._shrink(list(input_data), 9000, 1200)
        try:
            result = self._llm.invoke(msgs)
        except Exception as e:
            err = str(e)
            if "413" in err or "too large" in err.lower() or "tokens per minute" in err.lower():
                # one smaller retry: shorter context and only the latest message
                small = self._shrink([msgs[0]] + msgs[-1:] if len(msgs) > 1 else msgs, 4500, 800)
                result = self._llm.invoke(small)
            else:
                raise

        class ResponseMock:
            def __init__(self, content):
                self.content = content

        return ResponseMock(result.content)


# --- VOICE & PPTX HELPERS ---
def transcribe_audio(audio_bytes, api_key):
    """Transcribe audio using Groq Whisper."""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        client = GroqClient(api_key=api_key)
        with open(tmp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                model="whisper-large-v3",
                file=f,
                response_format="text",
            )
        return transcription if isinstance(transcription, str) else transcription.text
    except Exception as e:
        return f"Transcription error: {str(e)}"
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_pptx_as_docs(path, filename):
    prs = Presentation(path)
    text_runs = [
        "\n".join(
            shape.text.strip()
            for shape in slide.shapes
            if hasattr(shape, "text") and shape.text.strip()
        )
        for slide in prs.slides
    ]
    full = "\n\n".join([t for t in text_runs if t])
    return [Document(page_content=full, metadata={"source": filename})] if full else []


# --- FAST PERSISTENT LOADER ---
def get_textbook_filelist():
    base = "textbooks"
    return sorted(
        [
            fn
            for fn in os.listdir(base)
            if os.path.isfile(os.path.join(base, fn))
            and os.path.getsize(os.path.join(base, fn)) > 0
            and os.path.splitext(fn)[1].lower()
            in (".pdf", ".pptx", ".jpg", ".jpeg", ".png")
        ]
    )


def get_indexed_filelist():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r") as f:
            return json.load(f)
    return []


def save_indexed_filelist(files):
    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)
    with open(INDEX_FILE, "w") as f:
        json.dump(files, f)


@st.cache_resource(show_spinner=False)
def load_textbooks():
    """Returns (vectorstore, files in the textbooks folder, files that could not be read)."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    current_files = get_textbook_filelist()
    indexed = get_indexed_filelist()

    if os.path.exists(CHROMA_DIR) and current_files == indexed and current_files:
        return Chroma(
            persist_directory=CHROMA_DIR, embedding_function=embeddings
        ), current_files, []

    docs, failed = [], []
    for fn in current_files:
        path = os.path.join("textbooks", fn)
        ext = os.path.splitext(fn)[1].lower()
        try:
            if ext == ".pdf":
                loaded = PyPDFLoader(path).load()
            elif ext == ".pptx":
                loaded = load_pptx_as_docs(path, fn)
            else:
                loaded = [
                    Document(
                        page_content=f"Image file: {fn} (visual content not extracted yet)",
                        metadata={"source": fn},
                    )
                ]
            loaded = [d for d in loaded if d.page_content.strip()]
            if not loaded:
                failed.append(f"{fn} (no readable text, maybe a scanned PDF)")
                continue
            for d in loaded:
                d.metadata["source"] = fn
            docs.extend(loaded)
        except Exception as e:
            failed.append(f"{fn} ({str(e)[:60]})")

    if docs:
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(docs)
        # start from an empty index so rebuilding never duplicates old chunks
        try:
            Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings).delete_collection()
        except Exception:
            pass
        vectorstore = Chroma.from_documents(
            chunks, embeddings, persist_directory=CHROMA_DIR
        )
        save_indexed_filelist(current_files)
        return vectorstore, current_files, failed
    return None, [], failed


@st.cache_data(show_spinner=False)
def load_curriculums():
    curr_dict = {}
    curr_folder = "curriculums"
    if os.path.exists(curr_folder):
        for file in os.listdir(curr_folder):
            file_path = os.path.join(curr_folder, file)
            if os.path.isfile(file_path):
                course_name = os.path.splitext(file)[0].strip().lower()
                with open(file_path, "r", encoding="utf-8") as f:
                    curr_dict[course_name] = f.read().strip()
    return curr_dict


# --- LOGIN GATE (must be signed in to use the app) ---
user = auth.require_login()
edu_level = user["level"]

curriculum_db = load_curriculums()
_vs, _sources, _failed = load_textbooks()

# --- SESSION STATE ---
states = {
    "messages": [],
    "lecture_outline": None,
    "current_test": None,
    "test_feedback": None,
    "test_history": [],
    "last_response": "",
    "autoplay_audio": False,
    "last_processed_audio_id": None,
    "sources_list": _sources,
    "vectorstore": _vs,
    "kb_loaded": bool(_vs),
    "tts_voice": "troy",
}
for key, val in states.items():
    if key not in st.session_state:
        st.session_state[key] = val

st.session_state.vectorstore = _vs
st.session_state.sources_list = _sources
st.session_state.kb_loaded = bool(_vs)

st.markdown(
    '<div class="ns-eyebrow">Nua Scholar</div>', unsafe_allow_html=True
)
st.title("Your AI Lecturer")
st.markdown(
    '<p class="ns-sub">Ask questions, listen to explanations and sit practice exams, '
    "all based on your own textbooks.</p>",
    unsafe_allow_html=True,
)

# --- SIDEBAR ---
with st.sidebar:
    auth.sidebar_account(user)
    st.header(":material/tune: Settings")
    try:
        _secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        _secret_key = ""
    api_key = os.getenv("GROQ_API_KEY") or _secret_key or DEFAULT_API_KEY
    selected_model = GROQ_MODEL

    level = st.selectbox("Level", ["Beginner", "Intermediate", "Advanced"], index=1)
    if edu_level == "primary":
        year_opts = [f"P{i}" for i in range(1, 8)]
        term_label, term_opts = "Term", ["Term 1", "Term 2", "Term 3"]
        default_course, default_topic = "Primary Science", "The Human Body"
    elif edu_level == "secondary":
        year_opts = [f"S{i}" for i in range(1, 7)]
        term_label, term_opts = "Term", ["Term 1", "Term 2", "Term 3"]
        default_course, default_topic = "Biology", "Cell Structure"
    else:
        year_opts = [f"Year {i}" for i in range(1, 7)]
        term_label, term_opts = "Semester", ["Semester 1", "Semester 2"]
        default_course, default_topic = "Medical Sciences", "Anatomy"
    year = st.selectbox("Class" if edu_level != "university" else "Year", year_opts, index=0)
    semester = st.selectbox(term_label, term_opts, index=0)
    course = st.text_input("Course", value=default_course)
    topic = st.text_input("Focus Topic", value=default_topic)

    st.divider()
    st.header(":material/mic: Voice")
    audio_input = mic_recorder(
        start_prompt="Speak to Professor", stop_prompt="Process Voice", key="mic"
    )

    voice_options = {
        "Troy (Male, Professional)": "troy",
        "Diana (Female, Clear)": "diana",
        "Hannah (Female, Warm)": "hannah",
        "Austin (Male, Deep)": "austin",
        "Autumn (Female, Soft)": "daniel",
        "Daniel (Male, Natural)": "daniel",
    }
    chosen_voice_label = st.selectbox(
        "Professor Voice", list(voice_options.keys()), key="voice_label"
    )
    st.session_state.tts_voice = voice_options[chosen_voice_label]

    st.divider()
    st.header(":material/library_books: Knowledge Base")

    temp_uploaded = st.file_uploader(
        "Upload files for this session only",
        type=["pdf", "pptx", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="temp_uploader",
    )

    if temp_uploaded and st.button("Process Files Temporarily", icon=":material/sync:"):
        with st.spinner("Adding files to this session only..."):
            temp_docs = []
            for file in temp_uploaded:
                bytes_data = file.getvalue()
                ext = os.path.splitext(file.name)[1].lower()
                try:
                    if ext == ".pdf":
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pdf"
                        ) as tmp:
                            tmp.write(bytes_data)
                            loaded = PyPDFLoader(tmp.name).load()
                        os.unlink(tmp.name)
                    elif ext == ".pptx":
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=".pptx"
                        ) as tmp:
                            tmp.write(bytes_data)
                            loaded = load_pptx_as_docs(tmp.name, file.name)
                        os.unlink(tmp.name)
                    else:
                        loaded = [
                            Document(
                                page_content=f"Image uploaded: {file.name} (visual content not extracted yet)",
                                metadata={"source": file.name, "temporary": True},
                            )
                        ]
                    for d in loaded:
                        d.metadata["source"] = file.name
                        d.metadata["temporary"] = True
                    temp_docs.extend(loaded)
                except Exception as e:
                    st.warning(f"Could not process {file.name}")

            if temp_docs:
                chunks = RecursiveCharacterTextSplitter(
                    chunk_size=1000, chunk_overlap=200
                ).split_documents(temp_docs)
                if st.session_state.vectorstore is None:
                    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
                    st.session_state.vectorstore = Chroma.from_documents(
                        chunks, embeddings
                    )
                else:
                    st.session_state.vectorstore.add_documents(chunks)

                st.session_state.sources_list.extend(
                    [d.metadata["source"] for d in temp_docs]
                )
                st.session_state.kb_loaded = True
                st.success("Files added for this session only.", icon=":material/check_circle:")
                st.rerun()

    if st.session_state.kb_loaded:
        st.success(f"{len(st.session_state.sources_list)} files in session", icon=":material/check_circle:")
    else:
        st.warning("No files in current session. Upload above to use temporarily.")
    with st.expander(":material/menu_book: Files in the library"):
        if st.session_state.sources_list:
            for _f in dict.fromkeys(st.session_state.sources_list):
                st.write("• " + _f)
        else:
            st.write("The textbooks folder is empty.")
        for _f in _failed:
            st.warning("Could not read: " + _f)
    if st.button("Refresh library (after adding textbooks)", icon=":material/refresh:"):
        st.cache_resource.clear()
        st.rerun()

    st.divider()
    st.header(":material/folder_open: Digital Library")
    st.link_button("Open Google Drive Library", google_drive_link, icon=":material/cloud:")


# --- DASHBOARD NAVIGATION TABS ---
classroom_tabs = st.tabs(
    [
        ":material/forum: Lecture Chat",
        ":material/quiz: Exam Room & Transcript",
    ]
)

# ==================== TAB 2: EXAM ROOM ====================
@st.dialog("Practice Exam Room", width="large")
def exam_dialog():
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### :material/tune: Exam Settings")
        q_num = st.slider("Number of questions", 3, 20, 10, key="exam_dlg_questions")
        if st.button("Generate Exam", icon=":material/auto_awesome:", width="stretch"):
            if not api_key:
                st.error("Groq API Key required.")
                return
            llm = ChatGoogleGenerativeAI(model=selected_model, google_api_key=api_key)
            all_topics = [h.get("topic", "") for h in st.session_state.test_history] + [
                topic or "General"
            ]
            unique_topics = list(dict.fromkeys([t for t in all_topics if t]))
            test_prompt = (
                f"Generate a fresh {q_num}-question exam covering: {', '.join(unique_topics)}.\n"
                "Make questions different from previous tests.\n"
                "Format: Numbered questions with 4 clear MCQ options (A-D). Do NOT give answers."
            )
            try:
                st.session_state.current_test = llm.invoke(test_prompt).content
                st.session_state.test_feedback = None
                st.rerun()
            except Exception as e:
                st.error(f"Error generating exam: {e}")

        if st.session_state.current_test:
            st.divider()
            st.markdown("### :material/edit: Your Answers")
            student_ans = st.text_area(
                "Enter answers (e.g. 1.A, 2.C ...):",
                height=260,
                key="exam_dlg_ans",
            )
            if st.button("Submit for Grading", icon=":material/task_alt:", width="stretch"):
                if not api_key:
                    st.error("Groq API Key required.")
                    return
                llm = ChatGoogleGenerativeAI(model=selected_model, google_api_key=api_key)
                grading_prompt = f"""Grade this student's work professionally and provide corrections.
Topic: {topic or "General"}
Questions: {st.session_state.current_test}
Student Answers: {student_ans}
Provide:
- Percentage score (0-100)
- Letter grade (A-F)
- Detailed feedback with corrections (explain right answers where wrong, strengths, weaknesses)
"""
                try:
                    feedback = llm.invoke(grading_prompt).content
                    st.session_state.test_history.append(
                        {
                            "topic": topic or "General",
                            "test": st.session_state.current_test,
                            "answer": student_ans,
                            "feedback": feedback,
                        }
                    )
                    st.session_state.test_feedback = feedback
                    st.rerun()
                except Exception as e:
                    st.error(f"Error grading exam: {e}")

            if st.button("Clear & Start New Exam", icon=":material/delete:", width="stretch"):
                st.session_state.current_test = None
                st.session_state.test_feedback = None
                st.rerun()

    with col2:
        if st.session_state.test_feedback:
            st.markdown("### :material/grading: Assessment Results")
            st.markdown(st.session_state.test_feedback)
        elif st.session_state.current_test:
            st.markdown("### :material/format_list_numbered: Exam Questions")
            st.markdown(st.session_state.current_test)
        else:
            st.info("Click **Generate Exam** on the left to begin your practice session.")


with classroom_tabs[1]:
    st.subheader(":material/quiz: Exam Room & Transcripts")
    st.write("Launch a full-screen exam session or review your past results below.")

    if st.button("Open Exam Room", icon=":material/edit_note:", width="stretch", type="primary"):
        exam_dialog()

    st.divider()
    st.markdown("### :material/description: Session Transcripts")

    if st.session_state.test_history:
        report_text = f"ACADEMIC TRANSCRIPT: {course or 'General'}\n" + "=" * 40 + "\n"
        for h in st.session_state.test_history:
            report_text += (
                f"\nTopic: {h['topic']}\nFeedback:\n{h['feedback']}\n{'-' * 40}\n"
            )
        pdf_bytes = generate_pdf(report_text, "transcript.pdf")
        st.download_button(
            "Download Academic Transcript (PDF)",
            pdf_bytes,
            "academic_transcript.pdf",
            "application/pdf",
        )
        if st.button("Clear Transcript Database", icon=":material/delete:"):
            st.session_state.test_history = []
            st.rerun()
    else:
        st.write("Complete an exam session to populate transcript options.")


# ==================== TAB 1: LECTURE HALL ====================
with classroom_tabs[0]:
    st.subheader(":material/forum: Class Discussion")

    if not st.session_state.messages:
        first = (user.get("name") or "there").split()[0]
        img_col, txt_col = st.columns([1, 2], vertical_alignment="center")
        with img_col:
            st.image(
                theme.asset(
                    "welcome-primary.jpg" if edu_level == "primary" else "welcome-focus.jpg"
                ),
                width="stretch",
            )
        with txt_col:
            st.markdown(f"#### Welcome, {first}")
            st.write(
                f"Your lecturer is ready to teach **{topic}** in **{course}**. "
                "Type a question below, tap the microphone in the sidebar to speak, "
                "or start with one of these:"
            )
            starters = [
                (f"Explain {topic} step by step", ":material/school:"),
                (f"Give me a short summary of {topic}", ":material/summarize:"),
                (f"Ask me 3 quick questions on {topic}", ":material/help:"),
            ]
            for label, icon in starters:
                if st.button(label, icon=icon, key=f"starter_{label}"):
                    st.session_state["_starter"] = label
                    st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar=theme.avatar(msg["role"])):
            st.markdown(_md(msg["content"]))
            if msg["role"] == "assistant" and "image_url" in msg:
                st.image(msg["image_url"], caption=msg.get("image_caption", ""))

    if st.session_state.messages:
        try:
            pdf_bytes = generate_pdf_from_messages(st.session_state.messages, course)
        except Exception:
            pdf_bytes = None
        if pdf_bytes:
            st.download_button(
                "Download Full Lecture Discussion (PDF)",
                pdf_bytes,
                "NuaScholar_Lecture_Discussion.pdf",
                "application/pdf",
            )

    prompt = st.chat_input("Ask your professor...") or st.session_state.pop("_starter", None)
    if audio_input and audio_input.get("id") != st.session_state.get(
        "last_processed_audio_id"
    ):
        with st.spinner("Professor is listening..."):
            try:
                prompt = transcribe_audio(audio_input["bytes"], api_key)
                st.session_state.last_processed_audio_id = audio_input.get("id")
            except Exception as e:
                st.error(f"Error transcribing audio: {e}")

    if prompt:
        if not api_key:
            st.error("Please enter your Groq API Key.")
            st.stop()
        if not st.session_state.vectorstore:
            st.error("Knowledge Base not loaded yet.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=theme.avatar("user")):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=theme.avatar("assistant")):
            llm = ChatGoogleGenerativeAI(model=selected_model, google_api_key=api_key)
            full_response = ""
            generated_image_url = None
            generated_image_caption = None

            try:
                if (
                    key_len := len(st.session_state.messages) == 1
                    and not st.session_state.lecture_outline
                ):
                    st.session_state.lecture_outline = llm.invoke(
                        f"Give a clear structured outline for teaching {topic} in {course} at {level} level."
                    ).content
                    full_response += f"### Topic Outline\n{st.session_state.lecture_outline}\n\n---\n\n"

                context = ""
                references = []
                if st.session_state.vectorstore:
                    docs = st.session_state.vectorstore.as_retriever(
                        search_kwargs={"k": 4}
                    ).invoke(prompt)
                    context = "\n\n".join(
                        [
                            f"Source {d.metadata.get('source')}: {d.page_content}"
                            for d in docs
                        ]
                    )
                    references = [
                        f"**{d.metadata.get('source')}**: {d.page_content[:150]}..."
                        for d in docs
                    ]

                curr = _clip(curriculum_db.get(course.lower().strip(), "No curriculum found."), 1500)

                sys_msg = f"""You are a Professor teaching {course} to a {year} student in {semester}.
Current Focus Topic: {topic}
Curriculum: {curr}
RULES:
- You are currently lecturing specifically on: {topic}. Stay focused on this topic unless the student explicitly asks about something else.
- Use the provided textbook, pdf and pptx content found in textbook folder as your primary source.
- Reference it by name where relevant.
- If a topic is not covered, use general knowledge.
- Be detailed try to exhaust everything, professional, and follow the lecture outline.
- Never mention that you are using general knowledge or that textbooks are unavailable.
- You dont have to show an image if you dont have to.

VISUAL ILLUSTRATIONS (CRITICAL INSTRUCTIONS):
Whenever explaining a complex physical, scientific, biological, or abstract concept, you MUST request an illustration from the database. 
To do this, you must output EXACTLY this format with a SHORT search query (not a long description):
[GENERATE_IMAGE: "short search keyword"]

Example for a heart: [GENERATE_IMAGE: "human heart diagram"]
Example for a cell: [GENERATE_IMAGE: "animal cell"]

Textbook Context:
{context}"""

                history = [HumanMessage(content=sys_msg)] + [
                    HumanMessage(content=m["content"])
                    if m["role"] == "user"
                    else AIMessage(content=m["content"])
                    for m in st.session_state.messages[-3:]
                ]
                raw_answer = llm.invoke(history).content

                if "[GENERATE_IMAGE:" in raw_answer:
                    try:
                        start_idx = raw_answer.find('[GENERATE_IMAGE: "') + 18
                        end_idx = raw_answer.find('"]', start_idx)
                        search_query = raw_answer[start_idx:end_idx]
                        generated_image_caption = search_query

                        clean_answer = re.sub(
                            r'\[GENERATE_IMAGE:\s*"[^"]*"\]', "", raw_answer
                        ).strip()
                        full_response += clean_answer
                        st.session_state.last_response = clean_answer
                        st.markdown(_md(clean_answer))

                        with st.spinner(f"Searching library for: {search_query}..."):
                            wiki_url = "https://en.wikipedia.org/w/api.php"
                            headers = {
                                "User-Agent": "NuaScholar/1.0 (educational-tool)"
                            }

                            # Try original full-resolution image first
                            params = {
                                "action": "query",
                                "format": "json",
                                "prop": "pageimages",
                                "generator": "search",
                                "gsrsearch": search_query,
                                "gsrlimit": 5,
                                "piprop": "original",
                            }
                            response = requests.get(wiki_url, params=params, headers=headers, timeout=8)
                            data = response.json()
                            pages = data.get("query", {}).get("pages", {})

                            # Pick the first page that has an original image
                            for page_id, page_info in sorted(pages.items(), key=lambda x: x[1].get("index", 999)):
                                orig = page_info.get("original", {})
                                url = orig.get("source", "")
                                # Skip SVG and small images
                                if url and not url.lower().endswith(".svg"):
                                    w = orig.get("width", 0)
                                    h = orig.get("height", 0)
                                    if w >= 300 and h >= 200:
                                        generated_image_url = url
                                        break

                            # Fallback: high-res thumbnail
                            if not generated_image_url:
                                params["piprop"] = "thumbnail"
                                params["pithumbsize"] = 1200
                                response = requests.get(wiki_url, params=params, headers=headers, timeout=8)
                                data = response.json()
                                pages = data.get("query", {}).get("pages", {})
                                for page_id, page_info in sorted(pages.items(), key=lambda x: x[1].get("index", 999)):
                                    url = page_info.get("thumbnail", {}).get("source", "")
                                    if url and not url.lower().endswith(".svg"):
                                        generated_image_url = url
                                        break

                            if generated_image_url:
                                st.image(
                                    generated_image_url,
                                    caption=f"{search_query.title()} (via Wikipedia)",
                                    width="stretch",
                                )
                            else:
                                st.info(
                                    "No suitable diagram found in the database for this concept."
                                )

                    except Exception as e:
                        st.markdown(_md(raw_answer))
                        st.session_state.last_response = raw_answer
                        full_response += raw_answer
                        st.error(f"Image fetching error: {e}")
                else:
                    full_response += raw_answer
                    st.session_state.last_response = raw_answer
                    st.markdown(_md(raw_answer))

                if references:
                    with st.expander(":material/menu_book: References"):
                        for ref in references:
                            st.write(ref)

                history_entry = {"role": "assistant", "content": full_response}
                if generated_image_url:
                    history_entry["image_url"] = generated_image_url
                    history_entry["image_caption"] = generated_image_caption

                st.session_state.messages.append(history_entry)

                st.rerun()

            except Exception as e:
                if "429" in str(e) or "Rate limit" in str(e):
                    st.error(
                        "The AI service is busy right now. Please wait a moment and ask your question again."
                    )
                else:
                    st.error(f"An unexpected error occurred: {e}")
                st.stop()

    if st.session_state.get("last_response"):
        if st.button("Hear Professor's Response", icon=":material/volume_up:", width="stretch"):
            with st.spinner("Generating voice..."):
                try:
                    text_to_read = st.session_state.last_response
                    if len(text_to_read) > 1000:
                        cut_index = text_to_read.rfind(".", 0, 1000)
                        if cut_index == -1:
                            cut_index = 1000
                        tts_text = (
                            text_to_read[: cut_index + 1]
                            + " You can read the rest of my detailed explanation on the screen."
                        )
                    else:
                        tts_text = text_to_read

                    tts = gTTS(text=tts_text, lang="en")
                    fp = io.BytesIO()
                    tts.write_to_fp(fp)
                    fp.seek(0)
                    audio_bytes = fp.read()

                    st.audio(audio_bytes, format="audio/mpeg", autoplay=True)

                except Exception as e:
                    st.error(f"Error playing audio: {e}")
