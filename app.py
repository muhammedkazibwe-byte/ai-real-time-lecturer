import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.documents import Document
import os
import json
import tempfile
from gtts import gTTS
import io
from streamlit_mic_recorder import mic_recorder
from groq import Groq
from pptx import Presentation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# --- DIRECTORIES ---
os.makedirs("textbooks", exist_ok=True)
os.makedirs("curriculums", exist_ok=True)
CHROMA_DIR = "./chroma_db"
INDEX_FILE = "./chroma_db/indexed_files.json"
google_drive_link = "https://drive.google.com/drive/folders/1FQfoI42BOoOsUHWbhYk2BwygHig0ur-R?usp=sharing"

st.set_page_config(
    page_title="LearnMate", layout="wide", initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, sans-serif !important; }
    .main .block-container { padding: 2rem 2.5rem 4rem 2.5rem; max-width: 960px; }
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f1629 0%, #1a2744 100%) !important;
        border-right: 1px solid #1e3059;
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label { color: #94a3b8 !important; font-size: 0.75rem !important; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div,
    [data-testid="stSidebar"] [data-baseweb="input"] > div { background: #1e3059 !important; border: 1px solid #2d4a7a !important; border-radius: 8px !important; color: #e2e8f0 !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #f1f5f9 !important; font-size: 0.85rem !important; font-weight: 700 !important; text-transform: uppercase; letter-spacing: 0.08em; }
    [data-testid="stSidebar"] hr { border-color: #2d4a7a !important; margin: 0.75rem 0 !important; }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%; background: #1e3a6e !important;
        border: 1px solid #2d5aab !important; border-radius: 8px !important;
        color: #93c5fd !important; font-size: 0.82rem !important;
        font-weight: 500; transition: all 0.2s;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: #2d5aab !important; color: #fff !important;
        transform: translateY(-1px); box-shadow: 0 4px 12px rgba(45,90,171,0.4);
    }
    [data-testid="stSidebar"] .stSuccess { background: #052e16 !important; border-left: 3px solid #16a34a !important; border-radius: 8px; }
    [data-testid="stSidebar"] .stInfo { background: #0c1a3a !important; border-left: 3px solid #2563eb !important; border-radius: 8px; }
    [data-testid="stSidebar"] .stWarning { background: #1c1008 !important; border-left: 3px solid #d97706 !important; border-radius: 8px; }
    [data-testid="stSidebar"] a { color: #60a5fa !important; text-decoration: none; }
    [data-testid="stSidebar"] a:hover { color: #93c5fd !important; text-decoration: underline; }
    h1 { font-size: 2rem !important; font-weight: 700 !important; color: #0f172a !important; letter-spacing: -0.02em; }
    [data-testid="stChatMessage"] {
        border-radius: 14px !important; padding: 1rem 1.25rem !important;
        margin-bottom: 0.75rem !important; border: 1px solid #e2e8f0 !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
        background: #fff !important;
    }
    [data-testid="stChatMessage"][data-testid*="user"] { background: #eff6ff !important; border-color: #bfdbfe !important; }
    [data-testid="stChatInput"] textarea {
        border-radius: 12px !important; border: 1.5px solid #cbd5e1 !important;
        background: #f8fafc !important; font-size: 0.95rem !important;
    }
    [data-testid="stChatInput"] textarea:focus { border-color: #3b82f6 !important; }
    [data-testid="stExpander"] { border-radius: 10px !important; border: 1px solid #e2e8f0 !important; overflow: hidden; }
    div[data-testid="stExpander"] div[role="region"] { 
        max-height: 300px !important; 
        overflow-y: auto !important; 
        padding-right: 10px !important; 
    }
    div[data-testid="stExpander"] div[role="region"]::-webkit-scrollbar { width: 5px !important; }
    div[data-testid="stExpander"] div[role="region"]::-webkit-scrollbar-thumb { background: #cbd5e1 !important; border-radius: 3px !important; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- PDF GENERATION HELPER ---
def generate_pdf(content, filename):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    story.append(Paragraph("KMT Dynamics - LearnMate", styles["Title"]))
    story.append(Spacer(1, 12))
    for line in content.split("\n"):
        if line.strip():
            story.append(Paragraph(line.replace("\n", "<br/>"), styles["Normal"]))
            story.append(Spacer(1, 6))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# --- VOICE & PPTX HELPERS ---
def transcribe_audio(audio_bytes, api_key):
    client = Groq(api_key=api_key)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
        temp_audio.write(audio_bytes)
        temp_audio_path = temp_audio.name
    try:
        with open(temp_audio_path, "rb") as file:
            transcription = client.audio.transcriptions.create(
                file=(temp_audio_path, file.read()),
                model="whisper-large-v3",
                response_format="text",
            )
        return transcription
    finally:
        os.unlink(temp_audio_path)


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
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    current_files = get_textbook_filelist()
    indexed = get_indexed_filelist()

    if os.path.exists(CHROMA_DIR) and current_files == indexed and current_files:
        return Chroma(
            persist_directory=CHROMA_DIR, embedding_function=embeddings
        ), current_files

    docs = []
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
            for d in loaded:
                d.metadata["source"] = fn
            docs.extend(loaded)
        except:
            pass

    if docs:
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(docs)
        vectorstore = Chroma.from_documents(
            chunks, embeddings, persist_directory=CHROMA_DIR
        )
        save_indexed_filelist(current_files)
        return vectorstore, current_files
    return None, []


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


curriculum_db = load_curriculums()
_vs, _sources = load_textbooks()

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

st.title("🎓 LearnMate")

# --- SIDEBAR ---
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = os.getenv("GROQ_API_KEY", "") or st.text_input(
        "Groq API Key", type="password"
    )
    level = st.selectbox("Level", ["Beginner", "Intermediate", "Advanced"], index=1)
    year = st.selectbox(
        "Year", ["Year 1", "Year 2", "Year 3", "Year 4", "Year 5", "Year 6"], index=0
    )
    semester = st.selectbox("Semester", ["Semester 1", "Semester 2"], index=0)
    course = st.text_input("Course")
    topic = st.text_input("Focus Topic")

    st.divider()
    st.header("🎙️ Voice")
    audio_input = mic_recorder(
        start_prompt="Speak to Professor", stop_prompt="Process Voice", key="mic"
    )

    # Fixed voice options to match Orpheus model requirements
    voice_options = {
        "Troy (Male, Professional)": "troy",
        "Diana (Female, Clear)": "diana",
        "Hannah (Female, Warm)": "hannah",
        "Austin (Male, Deep)": "austin",
        "Autumn (Female, Soft)": "autumn",
        "Daniel (Male, Natural)": "daniel",
    }
    chosen_voice_label = st.selectbox(
        "Professor Voice", list(voice_options.keys()), key="voice_label"
    )
    st.session_state.tts_voice = voice_options[chosen_voice_label]

    st.divider()
    st.header("📚 Knowledge Base (Temporary Upload)")

    # Temporary uploader - files NOT saved permanently
    temp_uploaded = st.file_uploader(
        "Upload files for this session only",
        type=["pdf", "pptx", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="temp_uploader",
    )

    if temp_uploaded and st.button("🔄 Process Files Temporarily"):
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
                st.success("✅ Files added for this session only!")
                st.rerun()

    if st.session_state.kb_loaded:
        st.success(f"✅ {len(st.session_state.sources_list)} files in session")
        with st.expander("📖 View session files"):
            for src in st.session_state.sources_list:
                st.markdown(f"- `{src}`")
    else:
        st.warning("No files in current session. Upload above to use temporarily.")

    st.divider()
    with st.expander("📝 Exam Room", expanded=False):
        q_num = st.slider("Number of questions", 3, 20, 10, key="exam_num_questions")
        if st.button("🚀 Generate Exam"):
            if not api_key:
                st.error("Groq API Key required.")
                st.stop()
            llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)
            all_topics = [h.get("topic", "") for h in st.session_state.test_history] + [
                topic or "General"
            ]
            unique_topics = list(dict.fromkeys([t for t in all_topics if t]))
            test_prompt = f"""Generate a fresh {q_num}-question exam covering: {", ".join(unique_topics)}.
Make questions different from previous tests.
Format: Numbered questions with 4 clear MCQ options (A-D). Do NOT give answers."""
            st.session_state.current_test = llm.invoke(test_prompt).content
            st.rerun()

        @st.dialog("📝 Take Your Exam & Get Results")
        def exam_modal():
            if st.session_state.current_test:
                st.markdown("### Exam Questions")
                st.markdown(st.session_state.current_test)
                student_ans = st.text_area(
                    "Your Answers:", height=400, key="exam_modal_ans"
                )
                if st.button("📝 Submit for Grading", use_container_width=True):
                    if not api_key:
                        st.error("Groq API Key required.")
                        st.stop()
                    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)
                    grading_prompt = f"""Grade this student's work professionally and provide corrections.
Topic: {topic or "General"}
Questions: {st.session_state.current_test}
Student Answers: {student_ans}
Provide:
- Percentage score (0-100)
- Letter grade (A-F)
- Detailed feedback with corrections (explain right answers where wrong, strengths, weaknesses)
"""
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
                if st.session_state.test_feedback:
                    st.markdown("---")
                    st.markdown("### 🎓 Grading Results")
                    st.markdown(st.session_state.test_feedback)
                    if st.button("Close & Save (Clear for Next Exam)"):
                        st.session_state.current_test = None
                        st.session_state.test_feedback = None
                        st.rerun()

        if st.session_state.current_test:
            exam_modal()

        if st.session_state.test_history:
            report_text = (
                f"ACADEMIC TRANSCRIPT: {course or 'General'}\n" + "=" * 40 + "\n"
            )
            for h in st.session_state.test_history:
                report_text += (
                    f"\nTopic: {h['topic']}\nFeedback:\n{h['feedback']}\n{'-' * 40}\n"
                )
            pdf_bytes = generate_pdf(report_text, "transcript.pdf")
            st.download_button(
                "📥 Download Full Transcript (PDF)",
                pdf_bytes,
                "transcript.pdf",
                "application/pdf",
            )
            if st.button("🗑️ Clear All Records"):
                st.session_state.test_history = []
                st.rerun()

    st.divider()
    st.header("📚 Digital Library")
    st.link_button("☁️ Open Google Drive Library", google_drive_link)

    st.divider()
    st.header("🎬 Media")
    v_query = f"{topic} {course} lecture".replace(" ", "+")
    st.link_button(
        "🔗 Search YouTube Lectures",
        f"https://www.youtube.com/results?search_query={v_query}",
    )

# --- MAIN CHAT AREA ---
st.subheader("💬 Lecture Hall")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if st.session_state.messages:
    chat_text = "\n\n".join(
        [f"**{m['role'].title()}**:\n{m['content']}" for m in st.session_state.messages]
    )
    pdf_bytes = generate_pdf(chat_text, "lecture.pdf")
    st.download_button(
        "📥 Download Full Lecture (PDF)",
        pdf_bytes,
        "LearnMate_Lecture_Discussion.pdf",
        "application/pdf",
    )

prompt = st.chat_input("Ask your professor...")
if audio_input and audio_input.get("id") != st.session_state.get(
    "last_processed_audio_id"
):
    with st.spinner("Professor is listening..."):
        prompt = transcribe_audio(audio_input["bytes"], api_key)
        st.session_state.last_processed_audio_id = audio_input.get("id")

if prompt:
    if not api_key:
        st.error("Please enter your Groq API Key.")
        st.stop()
    if not st.session_state.vectorstore:
        st.error("Knowledge Base not loaded yet.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)
        full_response = ""
        if len(st.session_state.messages) == 1 and not st.session_state.lecture_outline:
            st.session_state.lecture_outline = llm.invoke(
                f"Give a clear structured outline for teaching {topic} in {course} at {level} level."
            ).content
            full_response += (
                f"### 📋 Topic Outline\n{st.session_state.lecture_outline}\n\n---\n\n"
            )

        context = ""
        references = []
        if st.session_state.vectorstore:
            docs = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": 4}
            ).invoke(prompt)
            context = "\n\n".join(
                [f"Source {d.metadata.get('source')}: {d.page_content}" for d in docs]
            )
            references = [
                f"📘 {d.metadata.get('source')}: {d.page_content[:150]}..."
                for d in docs
            ]

        curr = curriculum_db.get(course.lower().strip(), "No curriculum found.")
        sys_msg = f"""You are a Professor teaching {course} to a {year} student in {semester}.
Curriculum: {curr}
RULES:
- Use the provided textbook, pdf and pptx content found in textbook folder as your primary source.
- Reference it by name where relevant.
- If a topic is not covered, use general knowledge.
- Be detailed try to exhaust everything, professional, and follow the lecture outline.
- Never mention that you are using general knowledge or that textbooks are unavailable.
- Reference the Digital Library for further reading, but do not over reference it.
VISUAL ILLUSTRATIONS:
Whenever explaining a complex physical, scientific, biological, or abstract concept, you MUST provide a visual illustration. 
To do this, use standard Markdown image syntax pointing to the Pollinations AI image generation endpoint:
![Illustration of [Concept]](https://image.pollinations.ai/prompt/[URL_Encoded_Concept]?width=800&height=400&nologo=true)
Replace [URL_Encoded_Concept] with a highly descriptive prompt of what needs to be shown, using %20 for spaces. 
Example: If explaining a plant cell, output EXACTLY:
![Illustration of a plant cell](https://image.pollinations.ai/prompt/detailed%20educational%20diagram%20of%20a%20plant%20cell%20with%20organelles?width=800&height=400&nologo=true)
- Always ask for well defined lebelled images from pollinations Ai.
Textbook Context:
{context}"""

        history = [HumanMessage(content=sys_msg)] + [
            HumanMessage(content=m["content"])
            if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in st.session_state.messages[-5:]
        ]
        answer = llm.invoke(history).content
        full_response += answer
        st.markdown(full_response)

        if references:
            with st.expander("📚 References"):
                for ref in references:
                    st.write(ref)

        st.session_state.last_response = answer
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )
        st.session_state.autoplay_audio = True
        st.rerun()

if st.session_state.get("last_response") and st.session_state.get(
    "autoplay_audio", False
):
    with st.spinner("🔊 Professor is speaking..."):
        try:
            # FIX APPLIED HERE: Shorten to ~1000 chars to stay safely under the 1200 TPM limit
            text_to_read = st.session_state.last_response
            if len(text_to_read) > 1000:
                # Find the last period within the 1000 character limit to cut off naturally
                cut_index = text_to_read.rfind(".", 0, 1000)
                if cut_index == -1:
                    cut_index = 1000

                tts_text = (
                    text_to_read[: cut_index + 1]
                    + " You can read the rest of my detailed explanation on the screen."
                )
            else:
                tts_text = text_to_read

            tts_client = Groq(api_key=api_key)

            # Updated to use valid voice names and dynamic selection
            tts_response = tts_client.audio.speech.create(
                model="canopylabs/orpheus-v1-english",
                voice=st.session_state.get("tts_voice", "troy"),
                input=tts_text,
                response_format="wav",
            )
            audio_bytes = tts_response.read()
            st.audio(audio_bytes, format="audio/wav", autoplay=True)
        except Exception as e:
            st.warning(f"Voice unavailable: {e}")
        st.session_state.autoplay_audio = False

st.caption("LearnMate — Powered by KMT Dynamics")
