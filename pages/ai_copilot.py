"""Page: AI Maintenance Copilot — real-time streaming chat, slash picker, and 1-click PNG viz engine."""

from __future__ import annotations

import os
import time
from typing import Iterator

import streamlit as st

from src.copilot_engine import SLASH_COMMANDS, run_copilot_query
from src.ui_components import render_disclaimer, render_page_header
from src.workspace_data import active_owner_id, is_demo_mode, ws_categories

_LLM_PRESETS: dict[str, tuple[str, str]] = {
    "Local Analyst (No API Key)": ("", ""),
    "Google Gemini (OpenAI-compat)": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.5-flash"),
    "NVIDIA NIM": ("https://integrate.api.nvidia.com/v1", "meta/llama-3.1-70b-instruct"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "Local Ollama": ("http://localhost:11434/v1", "llama3.1"),
}


def _stream_markdown(text: str) -> Iterator[str]:
    words = text.split(" ")
    for idx in range(0, len(words), 6):
        chunk = " ".join(words[idx : idx + 6])
        yield chunk + (" " if idx + 6 < len(words) else "")
        time.sleep(0.002)


def render() -> None:
    render_page_header(
        "AI Maintenance Copilot",
        "Conversational fleet diagnostics, slash command picker, custom high-DPI chart generation, and 1-click PNG exports.",
        badge_text="Live Chat & Viz Engine",
        badge_tone="green",
    )

    if "copilot_messages" not in st.session_state:
        st.session_state["copilot_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **MachineGuard AI Copilot**. I query your real SQLite telemetry, "
                    "trained model evaluations, alerts, and retained audio recordings — never fabricated data.\n\n"
                    "Click a quick slash command below or type `/` followed by a command (`summary`, `models`, "
                    "`compare`, `alerts`, `spectrum`, `waveform`, `timeline`, `machines`, `help`)."
                ),
                "charts": [],
                "used_llm": False,
            }
        ]

    # Optional LLM Configuration (never hardcoded, runtime-only)
    top_l, top_r = st.columns([3.2, 1.0])
    with top_r:
        if len(st.session_state["copilot_messages"]) > 1:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.pop("copilot_messages", None)
                st.rerun()
    with top_l:
        exp_llm = st.expander("LLM Provider Configuration (Optional — works 100% locally without a key)", expanded=False)
    with exp_llm:
        lc1, lc2, lc3 = st.columns([1.2, 1.4, 1.2])
        with lc1:
            provider = st.selectbox("Provider", options=list(_LLM_PRESETS.keys()))
        default_url, default_model = _LLM_PRESETS[provider]
        with lc2:
            api_url = st.text_input("OpenAI-Compatible Base URL", value=default_url, placeholder="https://...")
            model_name = st.text_input("Model ID", value=default_model, placeholder="model name")
        with lc3:
            api_key = st.text_input(
                "API Key (session-only)",
                value=os.getenv("OPENAI_API_KEY", ""),
                type="password",
                help="Stored only in browser session memory; never logged or committed to Git.",
            )
            if provider == "Local Analyst (No API Key)":
                st.caption("Local SQL + Matplotlib engine active.")
            elif api_key:
                st.caption("BYO-LLM enrichment enabled.")
            else:
                st.caption("Enter an API key to enable LLM narrative enrichment.")

    # Quick Slash Command Bar
    st.markdown('<div class="mg-section-title" style="margin-top:4px;">Quick Commands &amp; Slash Picker</div>', unsafe_allow_html=True)
    quick_cmds = ["/summary", "/models", "/compare valves", "/alerts", "/spectrum electric_motors", "/waveform pumps", "/timeline", "/help"]
    q_cols = st.columns(4)
    queued_prompt: str | None = None
    for idx, cmd in enumerate(quick_cmds):
        with q_cols[idx % 4]:
            if st.button(cmd, key=f"copilot_chip_{idx}", use_container_width=True):
                queued_prompt = cmd

    # Interactive Category Picker for /compare, /spectrum, /waveform
    pc1, pc2, pc3 = st.columns([1.2, 1.8, 1.0])
    cats = ws_categories()
    cat_options = {c["slug"]: c["name"] for c in cats}
    with pc1:
        slash_action = st.selectbox(
            "Slash action",
            options=["/compare", "/spectrum", "/waveform"],
            label_visibility="collapsed",
        )
    with pc2:
        slash_cat = st.selectbox(
            "Target category",
            options=list(cat_options.keys()),
            format_func=lambda s: f"{cat_options[s]} ({s})",
            label_visibility="collapsed",
        )
    with pc3:
        if st.button("Run Slash Action", use_container_width=True):
            queued_prompt = f"{slash_action} {slash_cat}"

    # Render conversation history + inline PNG Download buttons
    for msg_idx, msg in enumerate(st.session_state["copilot_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("used_llm"):
                st.caption("Enriched via configured OpenAI-compatible LLM (grounded in live SQL telemetry).")
            for c_idx, ch in enumerate(msg.get("charts", [])):
                st.image(ch["png_bytes"], caption=ch["caption"], use_container_width=True)
                dl_col, _sp = st.columns([1.2, 3.0])
                with dl_col:
                    st.download_button(
                        "Download PNG",
                        data=ch["png_bytes"],
                        file_name=ch["filename"],
                        mime="image/png",
                        key=f"dl_png_{msg_idx}_{c_idx}",
                        use_container_width=True,
                    )

    # Chat input
    user_input = st.chat_input("Ask questions, request charts, or type / (e.g. /models, /compare pumps, /spectrum valves)...")
    prompt = queued_prompt or user_input

    if prompt:
        st.session_state["copilot_messages"].append({"role": "user", "content": prompt, "charts": [], "used_llm": False})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            status_box = st.empty()
            status_box.markdown('<div class="mg-thinking"><span class="mg-thinking-dot"></span>Thinking &amp; querying telemetry…</div>', unsafe_allow_html=True)
            resp = run_copilot_query(
                prompt,
                llm_api_url=api_url if provider != "Local Analyst (No API Key)" else "",
                llm_api_key=api_key if provider != "Local Analyst (No API Key)" else "",
                llm_model=model_name if provider != "Local Analyst (No API Key)" else "",
                owner_user_id=active_owner_id(),
                is_demo=is_demo_mode(),
            )
            status_box.empty()
            st.write_stream(_stream_markdown(resp.markdown))
            if resp.used_llm:
                st.caption("Enriched via configured OpenAI-compatible LLM (grounded in live SQL telemetry).")
            chart_dicts = []
            msg_num = len(st.session_state["copilot_messages"])
            for c_idx, ch in enumerate(resp.charts):
                st.image(ch.png_bytes, caption=ch.caption, use_container_width=True)
                dl_col, _sp = st.columns([1.2, 3.0])
                with dl_col:
                    st.download_button(
                        "Download PNG",
                        data=ch.png_bytes,
                        file_name=ch.filename,
                        mime="image/png",
                        key=f"dl_png_live_{msg_num}_{c_idx}",
                        use_container_width=True,
                    )
                chart_dicts.append({"title": ch.title, "filename": ch.filename, "png_bytes": ch.png_bytes, "caption": ch.caption})

        st.session_state["copilot_messages"].append(
            {
                "role": "assistant",
                "content": resp.markdown,
                "charts": chart_dicts,
                "used_llm": resp.used_llm,
            }
        )

    with st.expander("Slash Command Reference"):
        for cmd_name, desc in SLASH_COMMANDS:
            st.markdown(f"- **`{cmd_name}`** — {desc}")

    st.markdown("<div style='height:48px;'></div>", unsafe_allow_html=True)
    render_disclaimer()
