"""Streamlit authentication session helpers, server-verified opaque cookie persistence, and Demo banner."""

from __future__ import annotations

import json
import time
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from src.auth import DEMO_BANNER_TEXT, make_demo_user, revoke_session, validate_session

_COOKIE_NAME = "mg_session"


def _clear_workspace_state() -> None:
    for key in (
        "auth_mode",
        "auth_user",
        "auth_token",
        "selected_category_slug",
        "selected_detection_id",
        "last_upload_analysis",
        "copilot_messages",
        "preselect_category",
        "open_add_machine",
        "login_in_flight",
        "register_in_flight",
    ):
        st.session_state.pop(key, None)


def queue_set_cookie(token: str, max_age_sec: int) -> None:
    st.session_state["_pending_cookie_op"] = ("set", token, int(max_age_sec))


def queue_clear_cookie() -> None:
    st.session_state["_pending_cookie_op"] = ("clear", "", 0)


def flush_pending_cookie_op() -> None:
    """Apply pending opaque session cookie update onto parent document (always server-verified)."""
    op = st.session_state.pop("_pending_cookie_op", None)
    if not op:
        return
    action, token, max_age = op
    if action == "set":
        val_js = json.dumps(token)
        js = (
            f"const sec = window.parent.location.protocol === 'https:' ? '; Secure' : '';"
            f"window.parent.document.cookie = '{_COOKIE_NAME}=' + encodeURIComponent({val_js}) + "
            f"'; Path=/; Max-Age={int(max_age)}; SameSite=Lax' + sec;"
        )
    else:
        js = (
            f"const sec = window.parent.location.protocol === 'https:' ? '; Secure' : '';"
            f"window.parent.document.cookie = '{_COOKIE_NAME}=; Path=/; Max-Age=0; SameSite=Lax' + sec;"
        )
    components.html(f"<script>(function(){{try{{{js}}}catch(e){{}}}})();</script>", height=0, width=0)


def read_cookie_token() -> str | None:
    try:
        raw = st.context.cookies.get(_COOKIE_NAME)
        if raw and isinstance(raw, str) and len(raw) >= 20:
            return raw
    except Exception:
        return None
    return None


def restore_auth_state() -> None:
    """Restore and strictly verify server-side session on initial load or hard browser refresh."""
    # Active demo session lives in Streamlit session state only (never persisted to real DB)
    if st.session_state.get("auth_mode") == "demo":
        st.session_state["auth_user"] = make_demo_user()
        return

    token = st.session_state.get("auth_token") or read_cookie_token()
    if token:
        user = validate_session(token)
        if user is not None:
            st.session_state["auth_mode"] = "user"
            st.session_state["auth_user"] = user
            st.session_state["auth_token"] = token
            return
        # Expired or revoked token — wipe cleanly
        _clear_workspace_state()
        queue_clear_cookie()
        return

    # Unauthenticated visitor
    st.session_state.pop("auth_mode", None)
    st.session_state.pop("auth_user", None)
    st.session_state.pop("auth_token", None)


def complete_user_login(user: dict[str, Any], token: str, *, remember_me: bool, max_age_sec: int, welcome_msg: str) -> None:
    _clear_workspace_state()
    st.session_state["auth_mode"] = "user"
    st.session_state["auth_user"] = user
    st.session_state["auth_token"] = token
    st.session_state["current_page"] = "workspace_hub"
    st.session_state["_flash_toast"] = welcome_msg
    st.query_params.pop("page", None)
    # Persist opaque server-validated token across F5 refresh (TTL matches DB expiry)
    queue_set_cookie(token, max_age_sec if remember_me else max(3600, max_age_sec))
    st.rerun()


def enter_demo_mode() -> None:
    """Launch an isolated ephemeral demo session with zero DB writes."""
    # Revoke any prior real user session cleanly before entering sandbox
    prev_tok = st.session_state.get("auth_token")
    if prev_tok:
        revoke_session(prev_tok)
        queue_clear_cookie()
    _clear_workspace_state()
    st.session_state["auth_mode"] = "demo"
    st.session_state["auth_user"] = make_demo_user()
    st.session_state["current_page"] = "workspace_hub"
    st.session_state["_flash_toast"] = "Entered Demo Mode (isolated sample workspace)."
    st.query_params.pop("page", None)
    st.rerun()


def logout_and_return_home() -> None:
    token = st.session_state.get("auth_token") or read_cookie_token()
    if token:
        revoke_session(token)
    _clear_workspace_state()
    queue_clear_cookie()
    st.session_state["_fab_needs_cleanup"] = True
    st.session_state["public_route"] = "landing"
    st.session_state["current_page"] = "workspace_hub"
    st.session_state["_flash_toast"] = "You have been signed out securely."
    st.query_params.pop("page", None)
    st.rerun()


def exit_demo_mode() -> None:
    _clear_workspace_state()
    st.session_state["_fab_needs_cleanup"] = True
    st.session_state["public_route"] = "landing"
    st.session_state["current_page"] = "workspace_hub"
    st.session_state["_flash_toast"] = "Exited Demo Mode."
    st.query_params.pop("page", None)
    st.rerun()


def goto_public_route(route: str) -> None:
    st.session_state["public_route"] = route
    st.query_params.pop("page", None)
    st.rerun()


def remove_floating_assistant_dom() -> None:
    """Immediately detach the floating assistant widget & clear cached telemetry on public pages."""
    js = (
        "const d = window.parent.document;"
        "['mg-float-assistant-root','mg-float-assistant-style','mg-float-assistant-controller'].forEach(id => {"
        "  const el = d.getElementById(id); if (el) el.remove();"
        "});"
        "try { delete window.parent.__MG_TELEMETRY__; window.parent.sessionStorage.removeItem('mg_float_open'); } catch(_e) {}"
    )
    components.html(f"<script>(function(){{try{{{js}}}catch(e){{}}}})();</script>", height=0, width=0)


def render_public_shell_css() -> None:
    """Hide authenticated sidebar chrome on public Landing/Login/Register views."""
    st.markdown(
        """
        <style>
          [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
          }
          [data-testid="stMainBlockContainer"], .block-container {
            padding-top: 1.4rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
            max-width: 1280px !important;
            margin: 0 auto !important;
          }
          @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"], .block-container {
              padding-left: 0.9rem !important;
              padding-right: 0.9rem !important;
            }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
    if st.session_state.pop("_fab_needs_cleanup", False):
        remove_floating_assistant_dom()


def render_demo_banner() -> None:
    if st.session_state.get("auth_mode") != "demo":
        return
    c_txt, c_reg, c_exit = st.columns([3.8, 1.15, 0.85], vertical_alignment="center")
    with c_txt:
        st.markdown(
            f"""
            <div class="mg-demo-banner">
              <span class="mg-badge mg-badge-amber" style="margin-right:8px;"><span class="mg-badge-dot"></span>DEMO</span>
              <span>{DEMO_BANNER_TEXT}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_reg:
        if st.button("Create Account", key="demo_banner_reg", type="primary", use_container_width=True):
            _clear_workspace_state()
            st.session_state["public_route"] = "register"
            st.rerun()
    with c_exit:
        if st.button("Exit Demo", key="demo_banner_exit", use_container_width=True):
            exit_demo_mode()


def pop_flash_toast() -> None:
    msg = st.session_state.pop("_flash_toast", None)
    if msg:
        st.toast(msg)


def user_initials(full_name: str) -> str:
    parts = [p[0].upper() for p in (full_name or "U").strip().split() if p]
    return "".join(parts[:2]) or "U"
