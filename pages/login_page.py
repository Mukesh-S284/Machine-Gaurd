"""Dedicated Sign In page for MachineGuard AI."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src.auth import authenticate_user, request_password_reset
from src.auth_ui import complete_user_login, enter_demo_mode, goto_public_route
from src.config import config

_LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo_full_transparent.png"


@st.cache_data(show_spinner=False)
def _logo_uri() -> str:
    if not _LOGO.exists():
        return ""
    return f"data:image/png;base64,{base64.b64encode(_LOGO.read_bytes()).decode('ascii')}"


def render() -> None:
    if st.button("← Back to Home", key="login_back_home"):
        goto_public_route("landing")

    _sp_l, center, _sp_r = st.columns([1.05, 1.45, 1.05])
    with center:
        logo_uri = _logo_uri()
        img_html = (
            f'<img src="{logo_uri}" alt="MachineGuard AI" style="max-height:76px;width:auto;margin-bottom:8px;" />'
            if logo_uri
            else ""
        )
        st.markdown(
            f"""
            <div class="mg-auth-card-hdr mg-fade-in">
              {img_html}
              <h1 style="font-size:1.65rem;font-weight:800;color:#062849;margin:4px 0 4px 0;">Welcome Back</h1>
              <p style="font-size:0.88rem;color:#475569;margin:0;">Sign in to access your private MachineGuard AI workspace.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Placed outside form so show/hide updates password input immediately
        show_pw = st.checkbox("Show password", value=False, key="login_show_pw")

        with st.form("mg_login_form", clear_on_submit=False):
            email = st.text_input(
                "Email Address",
                placeholder="engineer@company.com",
                autocomplete="email",
                key="login_email",
            )
            password = st.text_input(
                "Password",
                type="default" if show_pw else "password",
                placeholder="Enter your password",
                autocomplete="current-password",
                key="login_password",
            )
            remember_me = st.checkbox(
                f"Remember me on this browser ({config.auth_remember_days} days)",
                value=False,
                key="login_remember",
            )
            submitted = st.form_submit_button(
                "Sign In",
                type="primary",
                use_container_width=True,
                disabled=bool(st.session_state.get("login_in_flight", False)),
            )

        if submitted:
            st.session_state["login_in_flight"] = True
            try:
                with st.spinner("Verifying credentials..."):
                    res = authenticate_user(email, password, remember_me=remember_me)
            finally:
                st.session_state["login_in_flight"] = False

            if res.ok and res.user and res.session_token:
                max_age = (
                    config.auth_remember_days * 86400
                    if remember_me
                    else config.auth_session_hours * 3600
                )
                complete_user_login(
                    res.user,
                    res.session_token,
                    remember_me=remember_me,
                    max_age_sec=max_age,
                    welcome_msg=res.message,
                )
            else:
                st.error(res.message)

        with st.expander("Forgot Password?"):
            st.caption("Enter your email address. For security, we return the same message whether or not an account exists.")
            reset_email = st.text_input("Account Email", placeholder="engineer@company.com", key="reset_email_input")
            if st.button("Request Password Reset", key="btn_reset_pw", use_container_width=True):
                ok_r, msg_r = request_password_reset(reset_email)
                if ok_r:
                    st.info(msg_r)
                else:
                    st.error(msg_r)

        st.markdown('<div class="mg-auth-divider"><span>OR</span></div>', unsafe_allow_html=True)

        a1, a2 = st.columns(2)
        with a1:
            if st.button("Create Account", key="login_goto_reg", use_container_width=True):
                goto_public_route("register")
        with a2:
            if st.button("Try Demo", key="login_try_demo", use_container_width=True):
                enter_demo_mode()

        st.caption("HR professionals & recruiters: click **Try Demo** to explore the sample dashboard without registering.")
