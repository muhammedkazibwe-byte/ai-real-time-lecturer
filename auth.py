"""Nua Scholar: login, sign-up and access rules (Supabase Auth).

Used by app.py and by every page in pages/.
Secrets needed (Streamlit Cloud -> Manage app -> Settings -> Secrets):
    SUPABASE_URL = "https://xxxx.supabase.co"
    SUPABASE_ANON_KEY = "your-anon-public-key"
"""
import os
import re

import streamlit as st

import theme

LEVELS = {
    "primary": "Primary (P1 to P7)",
    "secondary": "Secondary (S1 to S6)",
    "university": "University",
}
LAB_LEVELS = {"secondary", "university"}


def _cfg(name):
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return value or os.getenv(name, "")


def _pw(password):
    """Let students use any password length. Supabase itself needs 6+ characters,
    so very short passwords get a fixed invisible suffix (the same one every time)."""
    return password if len(password) >= 6 else password + "_nua_pad"


def _domain():
    """Hidden e-mail domain used to turn a username into the address Supabase needs."""
    return (_cfg("LOGIN_DOMAIN") or "nuascholar.app").strip().lstrip("@")


def _slug(username):
    return re.sub(r"[^a-z0-9._-]", "", username.strip().lower())


def _login_email(identifier):
    """A username becomes username@<hidden domain>. A real e-mail (older accounts) is used as typed."""
    identifier = identifier.strip()
    if "@" in identifier:
        return identifier
    slug = _slug(identifier)
    return f"{slug}@{_domain()}" if slug else ""


def _client():
    """One Supabase client per browser session (never shared between users)."""
    if "sb" not in st.session_state:
        url, key = _cfg("SUPABASE_URL"), _cfg("SUPABASE_ANON_KEY")
        if not url or not key:
            return None
        from supabase import create_client

        st.session_state["sb"] = create_client(url, key)
    return st.session_state["sb"]


def current_user():
    return st.session_state.get("user")


def can_use_lab(user):
    return bool(user) and user.get("level") in LAB_LEVELS


def _finish_login(sb, auth_user):
    meta = auth_user.user_metadata or {}
    name, level = meta.get("full_name"), None
    try:
        rows = (
            sb.table("profiles")
            .select("full_name,level")
            .eq("id", auth_user.id)
            .limit(1)
            .execute()
            .data
        )
        if rows:
            level = rows[0].get("level")
            name = rows[0].get("full_name") or name
    except Exception:
        pass
    if level not in LEVELS:
        level = meta.get("level") if meta.get("level") in LEVELS else "primary"
    st.session_state["user"] = {
        "id": auth_user.id,
        "email": auth_user.email,
        "name": name or (auth_user.email or "").split("@")[0],
        "level": level,
    }


def _login_form(sb):
    with st.form("login_form"):
        who = st.text_input("Username (or the email you signed up with)")
        password = st.text_input("Password", type="password")
        go = st.form_submit_button("Log in", width="stretch", type="primary")
    if go:
        email = _login_email(who)
        if not email or not password:
            st.error("Enter your username and password.")
            return
        try:
            res = sb.auth.sign_in_with_password({"email": email, "password": _pw(password)})
            _finish_login(sb, res.user)
            st.rerun()
        except Exception as e:
            msg = str(e).lower()
            if "confirm" in msg:
                st.error("This account was never confirmed. Ask the administrator to turn off email confirmation.")
            elif "rate" in msg or "too many" in msg:
                st.error("Too many tries from this network. Please wait a minute and try again.")
            else:
                st.error("Login failed. Check your username and password.")


def _signup_form(sb):
    with st.form("signup_form"):
        name = st.text_input("Full name")
        level = st.radio(
            "I am a",
            list(LEVELS.keys()),
            format_func=lambda k: LEVELS[k],
            horizontal=False,
        )
        username = st.text_input(
            "Choose a username", help="Letters, numbers, dot, dash or underscore. No spaces."
        )
        password = st.text_input("Password (any length)", type="password")
        contact = st.text_input("Parent or guardian email (optional)")
        go = st.form_submit_button(
            "Create my account", width="stretch", type="primary"
        )
    st.caption(":material/science: The Virtual Lab is for secondary and university students.")
    if go:
        slug = _slug(username)
        if not name.strip() or not slug or not password:
            st.error("Please fill in your name, a username and a password.")
            return
        if slug != username.strip().lower():
            st.error("The username may only use letters, numbers, dot, dash and underscore.")
            return
        try:
            res = sb.auth.sign_up(
                {
                    "email": f"{slug}@{_domain()}",
                    "password": _pw(password),
                    "options": {
                        "data": {
                            "full_name": name.strip(),
                            "level": level,
                            "contact_email": contact.strip(),
                            "username": slug,
                        }
                    },
                }
            )
            if res.session and res.user:
                _finish_login(sb, res.user)
                st.rerun()
            else:
                st.error(
                    "The account was made but cannot sign in yet: the administrator must turn "
                    "OFF 'Confirm email' in Supabase (Authentication > Sign In / Providers > Email)."
                )
        except Exception as e:
            msg = str(e).lower()
            if "already" in msg or "registered" in msg:
                st.error("That username is already taken. Please choose another one.")
            elif "rate" in msg or "too many" in msg:
                st.error("Too many sign-ups from this network right now. Wait a minute and try again.")
            elif "invalid" in msg and "email" in msg:
                st.error(
                    "Supabase rejected the hidden login address. The administrator should set "
                    "LOGIN_DOMAIN in the Secrets to a real domain."
                )
            else:
                st.error(f"Could not create the account: {e}")


HERO_CSS = """
<style>
.ns-hero{ min-height:600px; border-radius:18px; background-size:cover; background-position:center;
  padding:1.7rem 1.8rem; display:flex; flex-direction:column; justify-content:space-between; color:#fff; }
.ns-hero-logo{ height:42px; width:auto; align-self:flex-start; }
.ns-hero h2{ color:#fff !important; font-size:1.9rem !important; line-height:1.2; margin:0 0 .6rem 0; }
.ns-hero p{ color:#E8F1F0; max-width:30rem; margin:0 0 1.1rem 0; }
.ns-hero ul{ list-style:none; padding:0; margin:0; display:grid; gap:.6rem; }
.ns-hero li{ display:flex; gap:.7rem; align-items:center; font-weight:500; }
.ns-hero li svg{ width:22px; height:22px; stroke:#E9A23B; fill:none; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; flex:none; }
@media (max-width:640px){ .ns-hero{ min-height:300px; } .ns-hero h2{ font-size:1.4rem !important; } .ns-hero ul{ display:none; } }
</style>
"""

_I_BOOK = '<svg viewBox="0 0 24 24"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>'
_I_FLASK = '<svg viewBox="0 0 24 24"><path d="M10 2v7.5a2 2 0 0 1-.2.9L4.7 20.5a1 1 0 0 0 .9 1.5h12.8a1 1 0 0 0 .9-1.5l-5.1-10.1a2 2 0 0 1-.2-.9V2"/><path d="M8.5 2h7M7 16h10"/></svg>'
_I_CHECK = '<svg viewBox="0 0 24 24"><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1"/><path d="m9 14 2 2 4-4"/></svg>'


def _hero():
    return (
        f'<div class="ns-hero" style="background-image:linear-gradient(180deg,rgba(20,48,58,.5) 0%,rgba(20,48,58,.9) 100%),url({theme.data_uri("hero-campus.jpg")});">'
        f'<img class="ns-hero-logo" src="{theme.data_uri("logo-white.svg")}" alt="Nua Scholar">'
        "<div><h2>Learn it. Practise it. Master it.</h2>"
        "<p>Your AI lecturer, hands-on virtual labs and practice exams, all built around your own textbooks.</p>"
        f"<ul><li>{_I_BOOK}<span>Lectures that follow your curriculum</span></li>"
        f"<li>{_I_FLASK}<span>Virtual labs for science practicals</span></li>"
        f"<li>{_I_CHECK}<span>Practice exams with instant feedback</span></li></ul></div></div>"
    )


def require_login():
    """Show the login/sign-up screen and stop the page until the user is signed in."""
    user = current_user()
    if user:
        return user
    sb = _client()
    st.markdown(HERO_CSS, unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(_hero(), unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="ns-eyebrow">Welcome</div>', unsafe_allow_html=True)
            st.markdown("### Sign in to your classroom")
            if sb is None:
                st.error(
                    "Accounts are not set up yet. Add SUPABASE_URL and SUPABASE_ANON_KEY "
                    "in the app's Secrets."
                )
            else:
                login_tab, signup_tab = st.tabs(["Log in", "Sign up"])
                with login_tab:
                    _login_form(sb)
                with signup_tab:
                    _signup_form(sb)
    st.stop()


def sidebar_account(user):
    with st.sidebar:
        try:
            st.page_link("app.py", label="AI Lecturer", icon=":material/school:")
            if can_use_lab(user):
                st.page_link("pages/1_Virtual_Lab.py", label="Virtual Lab", icon=":material/science:")
        except Exception:
            pass
        st.divider()
        pic, who = st.columns([1, 3], vertical_alignment="center")
        pic.image(theme.asset("avatar-student.png"), width=46)
        who.markdown(f"**{user['name']}**")
        who.caption(LEVELS.get(user["level"], user["level"]))
        if st.button("Log out", key="logout_btn", icon=":material/logout:"):
            sb = st.session_state.get("sb")
            try:
                if sb:
                    sb.auth.sign_out()
            except Exception:
                pass
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.divider()
