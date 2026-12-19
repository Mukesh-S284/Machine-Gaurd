"""Public Landing Page for MachineGuard AI."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src.auth_ui import enter_demo_mode, goto_public_route
from src.config import config
from src.database import get_dashboard_metrics
from src.ui_components import svg_icon

_ASSETS = Path(__file__).resolve().parent.parent / "assets"
_LOGO = _ASSETS / "logo.png"
_PREVIEW = _ASSETS / "screenshots" / "workspace_hub.png"


@st.cache_data(show_spinner=False)
def _img_uri(path_str: str) -> str:
    p = Path(path_str)
    if not p.exists():
        return ""
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def render() -> None:
    # Public platform-level model count (zero private user data exposed)
    m_info = get_dashboard_metrics(owner_user_id=-1)
    models_ready = m_info["models_available"]
    total_cats = m_info["total_categories"]
    logo_uri = _img_uri(str(_LOGO))
    preview_uri = _img_uri(str(_PREVIEW))

    # --- Header Navigation ---
    h_brand, h_home, h_feat, h_about, h_in, h_get = st.columns(
        [2.4, 0.7, 0.85, 0.75, 0.9, 1.05], vertical_alignment="center"
    )
    with h_brand:
        img_tag = f'<img src="{logo_uri}" alt="MachineGuard AI" class="mg-land-logo" />' if logo_uri else ""
        st.markdown(
            f'<div class="mg-land-brand">{img_tag}<span>MachineGuard <b style="color:#f97316;">AI</b></span></div>',
            unsafe_allow_html=True,
        )
    with h_home:
        st.markdown('<a class="mg-land-navlink" href="#mg-hero">Home</a>', unsafe_allow_html=True)
    with h_feat:
        st.markdown('<a class="mg-land-navlink" href="#mg-features">Features</a>', unsafe_allow_html=True)
    with h_about:
        st.markdown('<a class="mg-land-navlink" href="#mg-about">About</a>', unsafe_allow_html=True)
    with h_in:
        if st.button("Sign In", key="land_hdr_signin", use_container_width=True):
            goto_public_route("login")
    with h_get:
        if st.button("Get Started", key="land_hdr_start", type="primary", use_container_width=True):
            goto_public_route("register")

    st.markdown('<div style="border-bottom:1px solid #e2e8f0;margin:10px 0 26px 0;"></div>', unsafe_allow_html=True)

    # --- Hero Section ---
    st.markdown('<div id="mg-hero"></div>', unsafe_allow_html=True)
    hero_l, hero_r = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
    with hero_l:
        st.markdown(
            f"""
            <div class="mg-fade-in">
              <span class="mg-badge mg-badge-green" style="margin-bottom:14px;">
                <span class="mg-badge-dot"></span>{models_ready} / {total_cats} Real Acoustic Models Ready
              </span>
              <h1 class="mg-land-h1">Intelligent Machine Monitoring. Smarter Industrial Decisions.</h1>
              <p class="mg-land-lead">
                Monitor industrial machines, analyse acoustic signals and identify abnormal machine behaviour
                using AI-powered audio intelligence.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Get Started", key="land_hero_start", type="primary", use_container_width=True):
                goto_public_route("register")
        with b2:
            if st.button("Try Live Demo", key="land_hero_demo", use_container_width=True):
                enter_demo_mode()
        st.caption("No account required for Demo Mode. Explore sample assets, real trained models, and signal workflows safely.")

    with hero_r:
        if preview_uri:
            st.markdown(
                f"""
                <div class="mg-land-preview mg-fade-in">
                  <div class="mg-land-preview-bar">
                    <span></span><span></span><span></span>
                    <small>MachineGuard AI — Workspace Console</small>
                  </div>
                  <img src="{preview_uri}" alt="MachineGuard AI Platform Preview" style="width:100%;display:block;border-radius:0 0 12px 12px;" />
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- Features Section ---
    st.markdown('<div id="mg-features" style="height:36px;"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="mg-land-sec-hdr">
          <h2>Platform Capabilities</h2>
          <p>Built on genuine audio signal processing, leak-free scikit-learn models, and persistent database workflows.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    features = [
        ("shield", "#f97316", "#fff7ed", "AI-Based Fault Detection", f"Binary Normal vs. Abnormal acoustic screening across {models_ready} trained industrial categories with honest model-availability gating."),
        ("mic", "#0284c7", "#f0f9ff", "Real-Time Audio Monitoring", "Browser WebRTC microphone capture decoupled from background inference with prediction smoothing and cooldown-gated alerts."),
        ("bar-chart", "#059669", "#ecfdf5", "Machine Health Analytics", "Live KPI overview, category distribution, alert severity breakdown, and held-out evaluation dashboards with confusion matrices."),
        ("activity", "#062849", "#eff6ff", "Audio Signal Analysis", "Validated WAV decoding, mono conversion, resampling, waveforms, STFT dB spectrograms, and MFCC/spectral feature extraction."),
        ("layers", "#d97706", "#fffbeb", "Detection History", "Searchable, filterable, sortable historical log of detections paired with downloadable PDF reports, CSV logs, and ZIP bundles."),
        ("server", "#062849", "#f1f5f9", "Industrial Machine Management", "Full asset CRUD across 12+ industrial categories with per-account data isolation and operational status tracking."),
    ]
    for i in range(0, len(features), 3):
        cols = st.columns(3, gap="medium")
        for col, (ico, fg, bg, title, desc) in zip(cols, features[i : i + 3]):
            with col:
                st.markdown(
                    f"""
                    <div class="mg-card mg-fade-in" style="min-height:178px;border-top:3px solid {fg};">
                      <div style="width:40px;height:40px;border-radius:10px;background:{bg};display:flex;align-items:center;justify-content:center;margin-bottom:12px;">
                        {svg_icon(ico, fg, 20)}
                      </div>
                      <h3 style="margin:0 0 6px 0;font-size:1.02rem;font-weight:800;color:#062849;">{title}</h3>
                      <p style="margin:0;font-size:0.84rem;color:#475569;line-height:1.5;">{desc}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- How It Works ---
    st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="mg-land-sec-hdr">
          <h2>How It Works</h2>
          <p>Five clear steps from raw industrial machine audio to actionable maintenance screening.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("1", "Register or Enter Demo Mode", "Create a private account with Argon2id security or launch the isolated Demo workspace in one click."),
        ("2", "Select a Machine Category", "Choose from 12+ industrial categories — each backed by an independent model registry."),
        ("3", "Upload Audio or Stream Live", "Provide a recorded WAV file or connect a live browser microphone where hardware permits."),
        ("4", "Analyse Machine Sound", "Unified preprocessing extracts acoustic features and invokes a compatible trained model."),
        ("5", "Review Detection Results", "Inspect waveforms, spectrograms, screening status, alerts, and exportable PDF/CSV reports."),
    ]
    scols = st.columns(5, gap="small")
    for col, (num, stitle, sdesc) in zip(scols, steps):
        with col:
            st.markdown(
                f"""
                <div class="mg-card mg-fade-in" style="min-height:178px;text-align:left;padding:16px;">
                  <div class="mg-step-num">{num}</div>
                  <div style="font-size:0.9rem;font-weight:800;color:#062849;margin:10px 0 6px 0;">{stitle}</div>
                  <div style="font-size:0.79rem;color:#475569;line-height:1.45;">{sdesc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --- About Section ---
    st.markdown('<div id="mg-about" style="height:30px;"></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="mg-card" style="padding:24px 28px;border-left:5px solid #f97316;">
          <h2 style="margin:0 0 8px 0;font-size:1.3rem;font-weight:800;color:#062849;">About MachineGuard AI</h2>
          <p style="margin:0;font-size:0.9rem;color:#334155;line-height:1.6;">
            MachineGuard AI is an acoustic predictive-maintenance screening platform built with Python, Streamlit,
            FastAPI, Librosa, SoundFile, Scikit-learn, SQLAlchemy, and WebRTC. Active models are trained on real
            public industrial recordings (MIMII DUE &amp; DCASE 2023/2024) using leak-free recording-level splits.
            Categories without trained datasets remain honestly labelled <strong>Training Required</strong>.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, cta3 = st.columns([1.2, 1.2, 2.0])
    with cta1:
        if st.button("Create Free Account", key="land_cta_reg", type="primary", use_container_width=True):
            goto_public_route("register")
    with cta2:
        if st.button("Sign In", key="land_cta_in", use_container_width=True):
            goto_public_route("login")

    # --- Footer ---
    st.markdown('<div style="border-top:1px solid #e2e8f0;margin:34px 0 14px 0;"></div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        contact_line = (
            f" · Contact: {config.support_email}"
            if config.support_email
            else ""
        )
        st.markdown(
            f'<div style="font-size:0.82rem;color:#475569;"><strong>MachineGuard AI</strong> — Intelligent Machine Monitoring. Early Fault Detection.{contact_line}</div>'
            '<div style="font-size:0.74rem;color:#64748b;margin-top:4px;">Acoustic screening decision-support tool. Does not replace qualified physical inspection or LOTO procedures.</div>',
            unsafe_allow_html=True,
        )
    with f2:
        with st.expander("Privacy Policy"):
            st.caption(
                "Registered account emails and Argon2id password hashes are stored securely in the configured application database "
                "solely to authenticate your session and isolate your machine records. Demo Mode runs strictly in memory and never "
                "writes to registered user accounts. No personal data is sold or shared with third-party advertisers."
            )
    with f3:
        with st.expander("Terms of Use"):
            st.caption(
                "MachineGuard AI provides acoustic screening indicators for predictive-maintenance support only. "
                "Model outputs are not guaranteed fault diagnoses and must not replace certified mechanical inspection, "
                "regulatory compliance checks, or lockout/tagout (LOTO) safety protocols."
            )
