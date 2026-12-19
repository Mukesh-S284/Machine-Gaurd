"""Dedicated New Account Registration page for MachineGuard AI."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src.auth import evaluate_password_strength, register_user
from src.auth_ui import complete_user_login, enter_demo_mode, goto_public_route
from src.config import config

_LOGO = Path(__file__).resolve().parent.parent / "assets" / "logo_full_transparent.png"


@st.cache_data(show_spinner=False)
def _logo_uri() -> str:
    if not _LOGO.exists():
        return ""
    return f"data:image/png;base64,{base64.b64encode(_LOGO.read_bytes()).decode('ascii')}"


def render() -> None:
    if st.button("← Back to Home", key="reg_back_home"):
        goto_public_route("landing")

    _sp_l, center, _sp_r = st.columns([0.95, 1.65, 0.95])
    with center:
        logo_uri = _logo_uri()
        img_html = (
            f'<img src="{logo_uri}" alt="MachineGuard AI" style="max-height:74px;width:auto;margin-bottom:8px;" />'
            if logo_uri
            else ""
        )
        st.markdown(
            f"""
            <div class="mg-auth-card-hdr mg-fade-in">
              {img_html}
              <h1 style="font-size:1.65rem;font-weight:800;color:#062849;margin:4px 0 4px 0;">Create Your Account</h1>
              <p style="font-size:0.88rem;color:#475569;margin:0;">Set up a private MachineGuard AI workspace secured with Argon2id.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Placed outside form so password strength updates live as user types
        full_name = st.text_input("Full Name *", placeholder="e.g., Priya Nair", key="reg_name")
        email = st.text_input("Email Address *", placeholder="engineer@company.com", key="reg_email")
        show_pw = st.checkbox("Show passwords", value=False, key="reg_show_pw")
        p1, p2 = st.columns(2)
        with p1:
            password = st.text_input(
                "Password *",
                type="default" if show_pw else "password",
                placeholder="Min 8 chars, A-Z, a-z, 0-9, !@#",
                key="reg_pw",
            )
        with p2:
            confirm_password = st.text_input(
                "Confirm Password *",
                type="default" if show_pw else "password",
                placeholder="Re-enter password",
                key="reg_pw_confirm",
            )

        score, label, missing = evaluate_password_strength(password)
        bar_colors = {0: "#e2e8f0", 1: "#dc2626", 2: "#d97706", 3: "#0284c7", 4: "#059669"}
        bar_pct = score * 25
        hint_html = (
            " · Missing: " + ", ".join(missing)
            if missing and password
            else (" · Meets all security requirements" if score >= 3 else "")
        )
        st.markdown(
            f"""
            <div style="margin:2px 0 10px 0;">
              <div style="display:flex;justify-content:space-between;font-size:0.75rem;color:#475569;margin-bottom:4px;">
                <span>Password Strength: <strong style="color:{bar_colors[score] if score else '#64748b'};">{label}</strong>{hint_html}</span>
              </div>
              <div class="mg-health-track" style="height:7px;margin:0;">
                <div class="mg-health-seg" style="width:{bar_pct}%;background:{bar_colors[score]};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if confirm_password and password != confirm_password:
            st.caption(":red[Passwords do not match yet.]")

        with st.expander("View Terms of Use & Privacy Summary"):
            st.caption(
                "Your email and Argon2id password hash are used exclusively to authenticate your session and isolate "
                "your machine records, detections, and alerts. Acoustic screening predictions are support indicators "
                "and do not replace qualified physical inspection or LOTO safety procedures."
            )

        accepted_terms = st.checkbox("I accept the Terms of Use and Privacy Policy *", value=False, key="reg_terms")

        if st.button(
            "Create Account",
            type="primary",
            use_container_width=True,
            key="reg_submit_btn",
            disabled=bool(st.session_state.get("register_in_flight", False)),
        ):
            st.session_state["register_in_flight"] = True
            try:
                with st.spinner("Creating your secure account..."):
                    res = register_user(
                        full_name=full_name,
                        email=email,
                        password=password,
                        confirm_password=confirm_password,
                        accepted_terms=accepted_terms,
                    )
            finally:
                st.session_state["register_in_flight"] = False

            if res.ok:
                if res.session_token and res.user:
                    st.success(res.message)
                    complete_user_login(
                        res.user,
                        res.session_token,
                        remember_me=False,
                        max_age_sec=config.auth_session_hours * 3600,
                        welcome_msg=res.message,
                    )
                else:
                    # Email verification required policy
                    st.info(res.message)
            else:
                st.error(res.message)

        if not config.auth_require_email_verification:
            st.caption("Email verification is not active because no outbound SMTP email provider is configured in this environment.")

        st.markdown('<div class="mg-auth-divider"><span>ALREADY HAVE AN ACCOUNT?</span></div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Sign In", key="reg_goto_login", use_container_width=True):
                goto_public_route("login")
        with b2:
            if st.button("Try Demo", key="reg_try_demo", use_container_width=True):
                enter_demo_mode()
