"""Nua Scholar: shared look and feel (logo, fonts, colours, avatars).

Every page calls setup_page() first so the whole app looks the same.
"""
import base64
import os

import streamlit as st

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def asset(name):
    return os.path.join(ASSETS, name)


def avatar(role):
    """Chat avatar: the lecturer for the AI, the student icon for the learner."""
    return asset("avatar-teacher.png") if role == "assistant" else asset("avatar-student.png")


@st.cache_resource(show_spinner=False)
def data_uri(name):
    mime = {
        "jpg": "image/jpeg",
        "png": "image/png",
        "svg": "image/svg+xml",
    }[name.rsplit(".", 1)[-1]]
    with open(asset(name), "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Poppins:wght@500;600;700&display=swap');
:root{
  --ink:#14303A; --lagoon:#1F7A74; --gold:#E9A23B; --terra:#C0502F;
  --cream:#FAF6EE; --sand:#F1ECDF; --line:#E2DACB; --muted:#5B6F76;
}
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {
  font-family:'Inter',-apple-system,'Segoe UI',Roboto,sans-serif !important;
}
.stApp{ background:var(--cream); color:var(--ink); }
header[data-testid="stHeader"]{ background:transparent; }
.main .block-container{ padding:2rem 2.5rem 3rem 2.5rem; max-width:1180px; }
h1,h2,h3,h4{ font-family:'Poppins','Inter',sans-serif !important; color:var(--ink); letter-spacing:-0.01em; }
h1{ font-size:2rem !important; font-weight:700 !important; }
h2{ font-weight:600 !important; } h3{ font-weight:600 !important; }
.ns-eyebrow{ font-size:.72rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; color:var(--lagoon); margin-bottom:.1rem; }
.ns-sub{ color:var(--muted); margin:-.4rem 0 1rem 0; }

/* sidebar */
[data-testid="stSidebar"]{ background:var(--sand) !important; border-right:1px solid var(--line); }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{
  font-size:.78rem !important; font-weight:600 !important; text-transform:uppercase; letter-spacing:.1em; color:var(--lagoon) !important; }
[data-testid="stSidebar"] label p{ font-size:.78rem; font-weight:500; color:var(--muted); }
[data-testid="stSidebar"] hr{ border-color:var(--line) !important; margin:.8rem 0 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] > div{ background:#fff !important; border:1px solid var(--line) !important; border-radius:8px !important; }

/* buttons */
.stButton > button, .stDownloadButton > button, .stLinkButton > a, [data-testid="stFormSubmitButton"] > button{
  border-radius:8px !important; font-weight:600 !important; border:1px solid var(--line) !important;
  background:#fff !important; color:var(--ink) !important; transition:all .15s; }
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover{
  border-color:var(--lagoon) !important; color:var(--lagoon) !important; }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"]{
  background:var(--lagoon) !important; border-color:var(--lagoon) !important; color:#fff !important; }
.stButton > button[kind="primary"]:hover{ background:#196862 !important; color:#fff !important; }

/* tabs */
.stTabs [data-baseweb="tab-list"]{ gap:.25rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"]{ font-weight:600; color:var(--muted); padding:.6rem 1rem; }
.stTabs [aria-selected="true"]{ color:var(--lagoon) !important; }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--lagoon) !important; }

/* chat */
[data-testid="stChatMessage"]{
  background:#fff !important; border:1px solid var(--line) !important; border-radius:14px !important;
  padding:1rem 1.25rem !important; margin-bottom:.75rem !important; box-shadow:0 1px 2px rgba(20,48,58,.05); }
[data-testid="stChatMessage"] img[src*="avatar"], [data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"] img{
  border-radius:50%; }
[data-testid="stChatMessage"] table{ display:block; overflow-x:auto; border-collapse:collapse; font-size:.88rem; margin:.5rem 0; }
[data-testid="stChatMessage"] th{ background:var(--sand); }
[data-testid="stChatMessage"] th, [data-testid="stChatMessage"] td{ border:1px solid var(--line); padding:6px 10px; vertical-align:top; }
[data-testid="stChatInput"] textarea{ border-radius:12px !important; }

/* inputs, expanders, alerts */
[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:12px !important; background:#fff; }
div[data-testid="stExpander"] div[role="region"]{ max-height:300px; overflow-y:auto; }
[data-testid="stAlert"]{ border-radius:10px; }
#MainMenu, footer{ visibility:hidden; }
[data-testid="stSidebarNav"]{ display:none; }
[data-testid="stHeading"] h3{ font-size:1.3rem !important; }
[data-testid="stChatMessage"] h1,[data-testid="stChatMessage"] h2,[data-testid="stChatMessage"] h3,[data-testid="stChatMessage"] h4{
  font-size:1.05rem !important; margin:.7rem 0 .3rem 0 !important; font-weight:600 !important; }

/* cards */
.ns-card{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:1.1rem 1.25rem; }
.ns-chip{ display:inline-block; font-size:.72rem; font-weight:600; color:var(--lagoon); background:#E3F0EE; border-radius:20px; padding:2px 10px; }
@media (max-width:640px){ .main .block-container{ padding:1.2rem 1rem 2rem 1rem; } h1{ font-size:1.6rem !important; } }
</style>
"""


def setup_page(title="Nua Scholar"):
    """Call first on every page: tab title/icon, logo, fonts and colours."""
    st.set_page_config(
        page_title=title,
        page_icon=asset("logo-mark.png"),
        layout="wide",
        initial_sidebar_state="auto",
    )
    try:
        st.logo(asset("logo.svg"), icon_image=asset("logo-mark.svg"), size="large")
    except Exception:
        pass
    st.markdown(CSS, unsafe_allow_html=True)
