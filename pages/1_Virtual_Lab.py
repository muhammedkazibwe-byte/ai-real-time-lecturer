import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

import auth

st.set_page_config(page_title="Nura Scholar Virtual Lab", layout="wide")

# The labs folder sits next to app.py (one level above this pages/ folder)
LABS_DIR = Path(__file__).resolve().parent.parent / "labs"

LABS = {
    "🧪 Titration (Chemistry)": {
        "file": "titration.html",
        "height": 1750,
        "aim": "Find the unknown concentration of an acid by titrating it against standard NaOH.",
        "skills": "Burette reading, rough and accurate titres, concordant results, mole calculations.",
    },
    "⚡ Electric Circuits (Physics)": {
        "file": "circuits.html",
        "height": 1500,
        "aim": "Measure current and voltage, discover Ohm's law, and compare series and parallel circuits.",
        "skills": "Ammeter and voltmeter use, V-I graphs, gradient as resistance, total resistance.",
    },
}

user = auth.current_user()
if not user:
    st.title("🧪 Virtual Lab")
    st.warning("Please log in first.")
    try:
        st.page_link("app.py", label="Go to the login page", icon="🔐")
    except Exception:
        st.write("Open the main page (first link in the left menu) to log in.")
    st.stop()

auth.sidebar_account(user)

if not auth.can_use_lab(user):
    st.title("🧪 Virtual Lab")
    st.info(
        "🔒 The Virtual Lab is for **secondary and university** students. "
        "Keep learning with your AI lecturer on the main page, and the lab will "
        "unlock when you move up."
    )
    try:
        st.page_link("app.py", label="Back to my lecturer", icon="🎓")
    except Exception:
        pass
    st.stop()

st.title("🧪 Virtual Lab")
st.caption(
    "Practise science practicals on screen before you try them for real. "
    "Mistakes here cost nothing."
)

choice = st.selectbox("Choose an experiment", list(LABS.keys()))
lab = LABS[choice]

col1, col2 = st.columns(2)
col1.info(f"**Aim:** {lab['aim']}")
col2.info(f"**Skills practised:** {lab['skills']}")

lab_path = LABS_DIR / lab["file"]
if lab_path.exists():
    lab_html = lab_path.read_text(encoding="utf-8")
    if hasattr(st, "iframe"):  # newer Streamlit versions
        st.iframe(lab_html, height=lab["height"])
    else:
        components.html(lab_html, height=lab["height"], scrolling=True)
else:
    st.error(
        f"Lab file not found: labs/{lab['file']}. "
        "Make sure the labs folder is uploaded next to app.py in your GitHub repo."
    )

st.divider()
with st.expander("💡 Ask the Professor about this experiment"):
    st.write(
        "Go back to **app** (top of the left menu), then ask the Professor in the Lecture Chat, "
        f"for example: *Explain the theory behind the {choice.split(' ', 1)[1]} experiment "
        "and the common mistakes students make.*"
    )
