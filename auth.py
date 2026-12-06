"""Nua Scholar: login, sign-up and access rules (Supabase Auth).

Used by app.py and by every page in pages/.
Secrets needed (Streamlit Cloud -> Manage app -> Settings -> Secrets):
    SUPABASE_URL = "https://xxxx.supabase.co"
    SUPABASE_ANON_KEY = "your-anon-public-key"
"""
import os

import streamlit as st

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
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        go = st.form_submit_button("Log in", use_container_width=True, type="primary")
    if go:
        if not email or not password:
            st.error("Enter your email and password.")
            return
        try:
            res = sb.auth.sign_in_with_password(
                {"email": email.strip(), "password": _pw(password)}
            )
            _finish_login(sb, res.user)
            st.rerun()
        except Exception as e:
            msg = str(e)
            if "confirm" in msg.lower():
                st.error("Please confirm your email first. Check your inbox.")
            else:
                st.error("Login failed. Check your email and password.")


def _signup_form(sb):
    with st.form("signup_form"):
        name = st.text_input("Full name")
        level = st.radio(
            "I am a",
            list(LEVELS.keys()),
            format_func=lambda k: LEVELS[k],
            horizontal=False,
        )
        email = st.text_input("Email (parents can use theirs for young learners)")
        password = st.text_input("Password", type="password")
        go = st.form_submit_button(
            "Create my account", use_container_width=True, type="primary"
        )
    st.caption("🧪 The Virtual Lab is for secondary and university students.")
    if go:
        if not name.strip() or not email.strip() or not password:
            st.error("Please fill in your name, email and a password.")
            return
        try:
            res = sb.auth.sign_up(
                {
                    "email": email.strip(),
                    "password": _pw(password),
                    "options": {"data": {"full_name": name.strip(), "level": level}},
                }
            )
            if res.session and res.user:
                _finish_login(sb, res.user)
                st.rerun()
            else:
                st.success(
                    "Account created! Check your email and click the confirmation link, then log in."
                )
        except Exception as e:
            st.error(f"Could not create the account: {e}")


def require_login():
    """Show the login/sign-up screen and stop the page until the user is signed in."""
    user = current_user()
    if user:
        return user
    sb = _client()
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        st.markdown("## 🎓 Nua Scholar")
        st.caption("Your AI lecturer. Log in or create an account to start learning.")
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
        st.markdown(f"**👤 {user['name']}**")
        st.caption(LEVELS.get(user["level"], user["level"]))
        if st.button("Log out", key="logout_btn"):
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
