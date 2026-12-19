"""Global floating bottom-right AI Assistant widget inspired by modern SaaS copilots.

Injects a persistent, draggable, expandable, dark-industrial robot-avatar chat widget into
the parent Streamlit document so it stays accessible on EVERY page.
- Powered directly by live SQLite telemetry injected into window.parent.__MG_TELEMETRY__.
- Optionally enriches responses & inline PNG charts via FastAPI POST /copilot/ask when reachable.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import streamlit.components.v1 as components

from src.config import config
from src.database import (
    get_dashboard_metrics,
    list_alerts,
    list_categories,
    list_detections,
    list_machines,
    list_model_evaluations,
)


def _cached_latest_evals() -> list[dict[str, Any]]:
    import time as _t

    global _EVAL_CACHE_AT, _EVAL_CACHE_DATA
    now = _t.monotonic()
    if _EVAL_CACHE_DATA is not None and (now - _EVAL_CACHE_AT) < 300.0:
        return _EVAL_CACHE_DATA
    evals_raw = list_model_evaluations()
    seen: set[str] = set()
    latest_evals: list[dict[str, Any]] = []
    for ev in evals_raw:
        slug = str(ev.get("category_slug", ""))
        if slug in seen:
            continue
        seen.add(slug)
        latest_evals.append(
            {
                "slug": slug,
                "category": ev["category_name"],
                "model": ev["model_name"],
                "version": ev["version"],
                "accuracy": round(float(ev["accuracy"]) * 100, 1),
                "precision": round(float(ev["precision"]) * 100, 1),
                "recall": round(float(ev["recall"]) * 100, 1),
                "f1": round(float(ev["f1_score"]) * 100, 1),
                "roc_auc": round(float(ev["roc_auc"]), 3) if ev.get("roc_auc") is not None else None,
                "dataset": ev.get("dataset_source", ""),
                "comparison": [
                    {
                        "name": c["model_name"],
                        "acc": round(float(c.get("accuracy") or 0) * 100, 1),
                        "f1": round(float(c.get("f1_score") or 0) * 100, 1),
                        "auc": round(float(c["roc_auc"]), 3) if c.get("roc_auc") is not None else None,
                    }
                    for c in (ev.get("comparison") or [])
                ],
            }
        )
    latest_evals.sort(key=lambda e: e["f1"], reverse=True)
    _EVAL_CACHE_DATA = latest_evals
    _EVAL_CACHE_AT = now
    return latest_evals


_EVAL_CACHE_AT: float = 0.0
_EVAL_CACHE_DATA: list[dict[str, Any]] | None = None
_ICON_CACHE: dict[int, str] = {}


def build_telemetry_payload(
    *,
    owner_user_id: int | None = None,
    is_demo: bool = False,
    metrics_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize live user-scoped DB state or isolated demo state for the floating assistant."""
    if is_demo:
        from src.demo_data import (
            get_demo_alerts,
            get_demo_categories,
            get_demo_dashboard_metrics,
            get_demo_detections,
            get_demo_machines,
        )

        metrics = metrics_override or get_demo_dashboard_metrics()
        cats = get_demo_categories()
        machines = get_demo_machines()
        alerts = get_demo_alerts()
        dets = get_demo_detections()
    else:
        metrics = metrics_override or get_dashboard_metrics(owner_user_id=owner_user_id)
        cats = list_categories(owner_user_id=owner_user_id)
        machines = list_machines(owner_user_id=owner_user_id)
        alerts = list_alerts(limit=50, owner_user_id=owner_user_id)
        dets = list_detections(limit=30, owner_user_id=owner_user_id)
    latest_evals = _cached_latest_evals()

    return {
        "apiBaseUrl": config.api_base_url,
        "metrics": {
            "totalMachines": metrics["total_machines"],
            "monitored": metrics["monitored_machines"],
            "normal": metrics["normal_machines"],
            "abnormal": metrics["abnormal_machines"],
            "detections": metrics["total_detections"],
            "totalAlerts": metrics["total_alerts"],
            "openAlerts": metrics["unresolved_alerts"],
            "modelsReady": metrics["models_available"],
            "totalCategories": metrics["total_categories"],
        },
        "readyCategories": [c["name"] for c in cats if c["model_available"]],
        "pendingCategories": [c["name"] for c in cats if not c["model_available"]],
        "machines": [
            {
                "code": m["machine_code"],
                "name": m["name"],
                "category": m["category_name"],
                "health": m["health_status"],
                "status": m["operational_status"],
            }
            for m in machines[:20]
        ],
        "openAlerts": [
            {
                "code": a["alert_code"],
                "machine": a["machine_code"],
                "severity": a["severity"],
                "title": a["title"],
            }
            for a in alerts
            if a["status"] == "Unresolved"
        ][:12],
        "recentDetections": [
            {
                "code": d["detection_code"],
                "machine": d["machine_code"],
                "category": d["category_name"],
                "result": d["prediction"],
                "mode": d["detection_mode"],
            }
            for d in dets[:10]
        ],
        "models": latest_evals,
    }


def _robot_svg(size: int = 34) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64" fill="none">'
        '<circle cx="32" cy="32" r="30" fill="#2dd4bf" fill-opacity="0.22"/>'
        '<line x1="32" y1="8" x2="32" y2="16" stroke="#e2f9f5" stroke-width="3" stroke-linecap="round"/>'
        '<circle cx="32" cy="7" r="3.5" fill="#34d399"/>'
        '<rect x="16" y="16" width="32" height="24" rx="10" fill="#f8fafc" stroke="#0f172a" stroke-width="2.5"/>'
        '<rect x="21" y="21" width="22" height="14" rx="6" fill="#0f172a"/>'
        '<rect x="25" y="25.5" width="5" height="5" rx="1.6" fill="#38bdf8"/>'
        '<rect x="34" y="25.5" width="5" height="5" rx="1.6" fill="#38bdf8"/>'
        '<rect x="10" y="24" width="6" height="8" rx="3" fill="#cbd5e1"/>'
        '<rect x="48" y="24" width="6" height="8" rx="3" fill="#cbd5e1"/>'
        '<path d="M21 43C21 40.8 22.8 39 25 39H39C41.2 39 43 40.8 43 43V53C43 55.2 41.2 57 39 57H25C22.8 57 21 55.2 21 53V43Z" fill="#e2e8f0" stroke="#0f172a" stroke-width="2"/>'
        '<circle cx="32" cy="48" r="4.5" fill="#38bdf8" fill-opacity="0.9"/>'
        '<circle cx="32" cy="48" r="2" fill="#ecfeff"/>'
        '<path d="M16 44C14.5 46 14 50 15.5 52.5" stroke="#cbd5e1" stroke-width="4" stroke-linecap="round"/>'
        '<path d="M48 44C49.5 46 50 50 48.5 52.5" stroke="#cbd5e1" stroke-width="4" stroke-linecap="round"/>'
        '</svg>'
    )


def _logo_icon_img(size: int = 44) -> str:
    if size in _ICON_CACHE:
        return _ICON_CACHE[size]
    p = config.assets_dir / "emblem.png"
    if not p.exists():
        p = config.assets_dir / "logo.png"
    if p.exists():
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        html = f'<img src="data:image/png;base64,{b64}" width="{size}" height="{size}" style="object-fit:contain;display:block;" alt="MachineGuard AI" />'
    else:
        html = _robot_svg(size)
    _ICON_CACHE[size] = html
    return html


def render_floating_assistant(
    *,
    owner_user_id: int | None = None,
    is_demo: bool = False,
    metrics_override: dict[str, Any] | None = None,
) -> None:
    """Inject or update the persistent floating bottom-right AI Assistant widget."""
    payload_json = json.dumps(
        build_telemetry_payload(owner_user_id=owner_user_id, is_demo=is_demo, metrics_override=metrics_override)
    ).replace("</", "<\\/")
    fab_icon = _logo_icon_img(44)
    robot_sm = _logo_icon_img(22)

    ctrl_js = r"""
(function() {
  const P = window;
  const doc = document;
  const fab = doc.getElementById("mg-fab-btn");
  const win = doc.getElementById("mg-win");
  const hdr = doc.getElementById("mg-win-hdr");
  const msgsEl = doc.getElementById("mg-msgs");
  const inputEl = doc.getElementById("mg-input");
  const root = doc.getElementById("mg-float-assistant-root");
  if (!fab || !win || !hdr || !msgsEl || !inputEl || !root) return;
  const robotSm = __ROBOT_SM__;
  const STORAGE_KEY = "mg_float_chat_v1";
  const OPEN_KEY = "mg_float_open_v1";

  const greeting = "Hello! I'm your MachineGuard AI Assistant. Ask about registered machines, open alerts, trained model accuracy, upload/WebRTC guides, or request live charts like `/models` or `/spectrum electric_motors`.";

  function loadHistory() {
    try {
      const raw = P.sessionStorage.getItem(STORAGE_KEY);
      if (raw) return JSON.parse(raw);
    } catch (_e) {}
    return [{ role: "bot", text: greeting, charts: [] }];
  }

  let history = loadHistory();
  function saveHistory() {
    try { P.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-24))); } catch (_e) {}
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function inlineFmt(s) {
    return esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code style='background:#f1f5f9;padding:1px 4px;border-radius:4px;color:#062849;'>$1</code>");
  }

  function formatText(txt) {
    const lines = String(txt || "").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i].trim();
      if (line.startsWith("|") && i + 1 < lines.length && lines[i + 1].trim().match(/^\|[\s\-:|]+\|$/)) {
        const headers = line.slice(1, -1).split("|").map(c => c.trim());
        let tbl = "<div style='overflow-x:auto;margin:6px 0;'><table style='width:100%;border-collapse:collapse;font-size:10.5px;'><thead><tr>";
        headers.forEach(h => { tbl += "<th style='text-align:left;padding:4px 6px;border-bottom:2px solid #062849;color:#062849;background:#f1f5f9;white-space:nowrap;'>" + inlineFmt(h) + "</th>"; });
        tbl += "</tr></thead><tbody>";
        i += 2;
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          const cells = lines[i].trim().slice(1, -1).split("|").map(c => c.trim());
          tbl += "<tr>";
          cells.forEach(c => { tbl += "<td style='padding:3px 6px;border-bottom:1px solid #e2e8f0;color:#1e293b;white-space:nowrap;'>" + inlineFmt(c) + "</td>"; });
          tbl += "</tr>";
          i++;
        }
        tbl += "</tbody></table></div>";
        out.push(tbl);
        continue;
      }
      if (line.startsWith("### ")) {
        out.push("<div style='font-size:12.6px;font-weight:800;color:#062849;margin:4px 0 3px 0;'>" + inlineFmt(line.slice(4)) + "</div>");
      } else if (line.startsWith("## ")) {
        out.push("<div style='font-size:13px;font-weight:800;color:#ea580c;margin:4px 0 3px 0;'>" + inlineFmt(line.slice(3)) + "</div>");
      } else if (line.startsWith("- ") || line.startsWith("• ")) {
        out.push("<div style='padding-left:10px;margin:2px 0;'>• " + inlineFmt(line.slice(2)) + "</div>");
      } else if (line === "---") {
        out.push("<hr style='border:none;border-top:1px solid #e2e8f0;margin:6px 0;'/>");
      } else if (line === "") {
        out.push("<div style='height:4px;'></div>");
      } else {
        out.push("<div>" + inlineFmt(line) + "</div>");
      }
      i++;
    }
    return out.join("");
  }

  function renderAll() {
    msgsEl.innerHTML = "";
    history.forEach((item) => {
      if (item.role === "user") {
        const row = doc.createElement("div");
        row.className = "mg-row-user";
        row.innerHTML = '<div class="mg-bubble-user">' + esc(item.text) + '</div>';
        msgsEl.appendChild(row);
      } else {
        const row = doc.createElement("div");
        row.className = "mg-row-bot";
        let chartsHtml = "";
        if (Array.isArray(item.charts)) {
          item.charts.forEach((ch) => {
            const src = "data:image/png;base64," + ch.png_base64;
            chartsHtml += '<div><img src="' + src + '" alt="' + esc(ch.title) + '" /><br/><a class="mg-dl-link" href="' + src + '" download="' + esc(ch.filename) + '">⬇ Download PNG</a></div>';
          });
        }
        row.innerHTML = '<div class="mg-avatar-sm">' + robotSm + '</div><div class="mg-bubble-bot">' + formatText(item.text) + chartsHtml + '</div>';
        msgsEl.appendChild(row);
      }
    });
    msgsEl.scrollTop = msgsEl.scrollHeight;
  }

  function localAnswer(query) {
    const t = P.__MG_TELEMETRY__;
    if (!t) return "Telemetry initializing — please try again in a moment.";
    const m = t.metrics;
    const q = query.toLowerCase();
    if (q.includes("model") || q.includes("accur") || q.includes("f1") || q.includes("score") || q.includes("auc")) {
      const lines = ["### Model Registry Summary (" + m.modelsReady + " / " + m.totalCategories + " Ready)", ""];
      lines.push("| Category | Model | Acc | F1 | AUC |");
      lines.push("|---|---|---|---|---|");
      t.models.forEach(x => lines.push("| " + x.category + " | " + x.model + " | " + x.accuracy + "% | " + x.f1 + "% | " + (x.roc_auc != null ? x.roc_auc : "N/A") + " |"));
      lines.push("", "**Training Required:** " + (t.pendingCategories.join(", ") || "None"));
      return lines.join("\n");
    }
    if (q.includes("alert") || q.includes("warning") || q.includes("critical") || q.includes("fault")) {
      if (!t.openAlerts.length) return "There are currently **0 unresolved alerts** (" + m.totalAlerts + " total recorded).";
      return "**Open Alerts (" + t.openAlerts.length + "):**\n" + t.openAlerts.map(a => "- `" + a.code + "` [" + a.severity + "] **" + a.machine + "** — " + a.title).join("\n");
    }
    if (q.includes("machine") || q.includes("asset")) {
      if (!t.machines.length) return "**0 machines** are registered yet. Open **Machine Management** to register one.";
      return "**Registered Machines (" + t.machines.length + "):**\n" + t.machines.map(x => "- `" + x.code + "` — " + x.name + " (" + x.category + ") · Health: **" + x.health + "**").join("\n");
    }
    if (q.includes("live") || q.includes("mic") || q.includes("webrtc")) {
      return "### Live Microphone Monitoring\n- Open **Live Monitoring** in the sidebar.\n- Pick a trained category & registered machine.\n- Click **START** in WebRTC & allow microphone permission (`localhost` or `https://`).\n- Click **START MONITORING**.";
    }
    if (q.includes("upload") || q.includes("wav")) {
      return "### Audio Upload Analysis\n- Open **Audio Upload** in the sidebar.\n- Select category & machine, upload a `.wav` file (max 25 MB).\n- Inspect waveform/spectrogram, run inference, and export PDF/CSV.";
    }
    const top = t.models[0];
    return "### Fleet Summary\n- Registered Machines: **" + m.totalMachines + "** (Live: " + m.monitored + ")\n- Total Detections: **" + m.detections + "** (Abnormal: " + m.abnormal + ")\n- Open Alerts: **" + m.openAlerts + "** / " + m.totalAlerts + "\n- Models Ready: **" + m.modelsReady + "/" + m.totalCategories + "**" + (top ? "\n- Top Model: **" + top.category + "** (**" + top.f1 + "% F1**, AUC " + (top.roc_auc ?? "N/A") + ")" : "");
  }

  async function sendQuery(rawText) {
    const q = (rawText || "").trim();
    if (!q) return;
    inputEl.value = "";
    history.push({ role: "user", text: q, charts: [] });
    renderAll();

    const thinkRow = doc.createElement("div");
    thinkRow.className = "mg-row-bot";
    thinkRow.innerHTML = '<div class="mg-avatar-sm">' + robotSm + '</div><div class="mg-bubble-bot"><div class="mg-dots"><span></span><span></span><span></span></div></div>';
    msgsEl.appendChild(thinkRow);
    msgsEl.scrollTop = msgsEl.scrollHeight;

    let answerText = "";
    let charts = [];
    try {
      const apiBase = (P.__MG_TELEMETRY__ && P.__MG_TELEMETRY__.apiBaseUrl) || "http://127.0.0.1:8000";
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 5000);
      const res = await P.fetch(apiBase.replace(/\/$/, "") + "/copilot/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
        signal: ctrl.signal,
      });
      clearTimeout(timer);
      if (res.ok) {
        const data = await res.json();
        answerText = data.markdown || localAnswer(q);
        charts = Array.isArray(data.charts) ? data.charts.slice(0, 1) : [];
      } else {
        answerText = localAnswer(q);
      }
    } catch (_err) {
      await new Promise(r => setTimeout(r, 240));
      answerText = localAnswer(q);
    }

    thinkRow.remove();
    history.push({ role: "bot", text: answerText, charts: charts });
    saveHistory();
    renderAll();
  }

  function setOpen(open) {
    win.classList.toggle("open", open);
    try { P.sessionStorage.setItem(OPEN_KEY, open ? "1" : "0"); } catch (_e) {}
    if (open) setTimeout(() => inputEl.focus(), 60);
  }

  function resetChat() {
    history = [{ role: "bot", text: greeting, charts: [] }];
    saveHistory();
    renderAll();
  }

  fab.addEventListener("click", () => setOpen(!win.classList.contains("open")));
  doc.getElementById("mg-btn-close").addEventListener("click", () => setOpen(false));
  doc.getElementById("mg-btn-expand").addEventListener("click", () => win.classList.toggle("expanded"));
  doc.getElementById("mg-btn-clear").addEventListener("click", resetChat);
  doc.getElementById("mg-reset-btn").addEventListener("click", resetChat);
  doc.getElementById("mg-send-btn").addEventListener("click", () => sendQuery(inputEl.value));
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendQuery(inputEl.value);
    }
  });
  root.querySelectorAll(".mg-chip").forEach((btn) => {
    btn.addEventListener("click", () => sendQuery(btn.getAttribute("data-q")));
  });

  let dragging = false, startX = 0, startY = 0, initLeft = 0, initTop = 0;
  hdr.addEventListener("mousedown", (e) => {
    if (e.target.closest("button")) return;
    dragging = true;
    const rect = win.getBoundingClientRect();
    win.style.right = "auto";
    win.style.bottom = "auto";
    win.style.left = rect.left + "px";
    win.style.top = rect.top + "px";
    startX = e.clientX;
    startY = e.clientY;
    initLeft = rect.left;
    initTop = rect.top;
  });
  doc.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    const nx = Math.max(8, Math.min(P.innerWidth - win.offsetWidth - 8, initLeft + (e.clientX - startX)));
    const ny = Math.max(8, Math.min(P.innerHeight - win.offsetHeight - 8, initTop + (e.clientY - startY)));
    win.style.left = nx + "px";
    win.style.top = ny + "px";
  });
  doc.addEventListener("mouseup", () => { dragging = false; });

  renderAll();
  try {
    if (P.sessionStorage.getItem(OPEN_KEY) === "1") setOpen(true);
  } catch (_e) {}
})();
"""
    ctrl_js_json = json.dumps(ctrl_js.replace("__ROBOT_SM__", json.dumps(robot_sm))).replace("</", "<\\/")

    html = f"""
    <script>
    (function() {{
      const payload = {payload_json};
      const P = window.parent;
      if (!P || !P.document || !P.document.body) return;
      const doc = P.document;
      P.__MG_TELEMETRY__ = payload;

      // Update badge count on existing instance across reruns
      const existingBadge = doc.getElementById("mg-fab-badge");
      if (existingBadge) {{
        const oc = payload.metrics.openAlerts || 0;
        existingBadge.textContent = oc > 0 ? String(oc) : "";
        existingBadge.style.display = oc > 0 ? "flex" : "none";
      }}
      const existingSub = doc.getElementById("mg-win-sub");
      if (existingSub) {{
        existingSub.textContent = payload.metrics.modelsReady + "/" + payload.metrics.totalCategories + " models ready · Live SQL";
      }}

      if (doc.getElementById("mg-float-assistant-root")) return;

      const style = doc.createElement("style");
      style.id = "mg-float-assistant-style";
      style.textContent = `
        #mg-fab-btn {{
          position: fixed;
          right: 24px;
          bottom: 22px;
          width: 64px;
          height: 64px;
          border-radius: 50%;
          border: 3px solid #f97316;
          background: #ffffff;
          box-shadow: 0 0 22px rgba(249, 115, 22, 0.42), 0 8px 24px rgba(6, 40, 73, 0.28);
          cursor: pointer;
          z-index: 999998;
          display: flex;
          align-items: center;
          justify-content: center;
          transition: transform 0.2s ease, box-shadow 0.2s ease;
          padding: 4px;
          overflow: visible;
        }}
        #mg-fab-btn:hover {{
          transform: scale(1.08);
          box-shadow: 0 0 28px rgba(249, 115, 22, 0.6), 0 10px 28px rgba(6, 40, 73, 0.36);
        }}
        #mg-fab-badge {{
          position: absolute;
          top: -3px;
          right: -3px;
          min-width: 20px;
          height: 20px;
          border-radius: 999px;
          background: #dc2626;
          color: #fff;
          font-size: 11px;
          font-weight: 700;
          align-items: center;
          justify-content: center;
          padding: 0 5px;
          border: 2px solid #ffffff;
          display: none;
          font-family: Inter, Segoe UI, sans-serif;
        }}
        #mg-win {{
          position: fixed;
          right: 24px;
          bottom: 98px;
          width: 400px;
          height: 530px;
          max-width: calc(100vw - 32px);
          max-height: calc(100vh - 122px);
          border-radius: 16px;
          background: #ffffff;
          border: 1px solid #cbd5e1;
          box-shadow: 0 22px 54px rgba(6, 40, 73, 0.24);
          z-index: 999999;
          display: none;
          flex-direction: column;
          overflow: hidden;
          font-family: Inter, Segoe UI, system-ui, sans-serif;
          color: #0f172a;
        }}
        #mg-win.open {{ display: flex; }}
        #mg-win.expanded {{ width: 540px; height: 625px; }}
        #mg-win-hdr {{
          background: linear-gradient(90deg, #062849 0%, #0b3a66 100%);
          border-bottom: 3px solid #f97316;
          padding: 11px 13px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
          cursor: grab;
          user-select: none;
        }}
        #mg-win-hdr:active {{ cursor: grabbing; }}
        .mg-hdr-left {{ display: flex; align-items: center; gap: 9px; min-width: 0; }}
        .mg-hdr-title {{ font-size: 13.5px; font-weight: 700; color: #ffffff; line-height: 1.15; }}
        .mg-hdr-sub {{ font-size: 10.5px; color: #fdba74; font-weight: 500; }}
        .mg-hdr-actions {{ display: flex; align-items: center; gap: 3px; flex-shrink: 0; }}
        .mg-icon-btn {{
          width: 28px; height: 28px; border-radius: 7px; border: 1px solid transparent;
          background: transparent; color: #e2e8f0; cursor: pointer;
          display: flex; align-items: center; justify-content: center;
          font-size: 14px; transition: all 0.14s ease;
        }}
        .mg-icon-btn:hover {{ background: rgba(249, 115, 22, 0.28); color: #fff; border-color: rgba(249, 115, 22, 0.5); }}
        #mg-disclaimer-pill {{
          margin: 10px 12px 6px 12px;
          padding: 8px 11px;
          border-radius: 9px;
          background: #fff7ed;
          border: 1px solid #fed7aa;
          color: #9a3412;
          font-size: 10.5px;
          line-height: 1.4;
        }}
        #mg-msgs {{
          flex: 1;
          overflow-y: auto;
          padding: 8px 12px 10px 12px;
          background: #f8fafc;
          display: flex;
          flex-direction: column;
          gap: 10px;
        }}
        .mg-row-bot {{ display: flex; align-items: flex-end; gap: 8px; max-width: 96%; }}
        .mg-row-user {{ display: flex; justify-content: flex-end; }}
        .mg-avatar-sm {{
          width: 28px; height: 28px; border-radius: 50%; flex-shrink: 0;
          background: #ffffff; border: 1.5px solid #f97316;
          display: flex; align-items: center; justify-content: center; overflow: hidden; padding: 2px;
        }}
        .mg-bubble-bot {{
          background: #ffffff;
          border: 1px solid #e2e8f0;
          color: #0f172a;
          padding: 9px 12px;
          border-radius: 12px 12px 12px 3px;
          font-size: 12.1px;
          line-height: 1.48;
          box-shadow: 0 2px 6px rgba(6, 40, 73, 0.05);
          word-wrap: break-word;
          overflow-x: auto;
        }}
        .mg-bubble-bot img {{
          max-width: 100%; border-radius: 8px; margin-top: 8px;
          border: 1px solid #e2e8f0;
        }}
        .mg-dl-link {{
          display: inline-block; margin-top: 5px; font-size: 10.5px; font-weight: 700;
          color: #062849; text-decoration: none; border: 1px solid #cbd5e1;
          border-radius: 6px; padding: 3px 9px; background: #f8fafc;
        }}
        .mg-dl-link:hover {{ background: #fff7ed; border-color: #f97316; color: #c2410c; }}
        .mg-bubble-user {{
          background: linear-gradient(135deg, #062849 0%, #0b3a66 100%);
          color: #fff;
          padding: 8px 12px;
          border-radius: 12px 12px 3px 12px;
          font-size: 12.2px;
          line-height: 1.42;
          max-width: 82%;
          word-wrap: break-word;
        }}
        #mg-chips {{
          padding: 6px 12px 8px 12px;
          background: #ffffff;
          border-top: 1px solid #f1f5f9;
          display: flex;
          flex-wrap: wrap;
          gap: 5px;
        }}
        .mg-chip {{
          background: #f8fafc;
          border: 1px solid #cbd5e1;
          color: #062849;
          border-radius: 999px;
          padding: 4px 10px;
          font-size: 10.5px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.14s ease;
        }}
        .mg-chip:hover {{ background: #fff7ed; color: #c2410c; border-color: #f97316; }}
        #mg-input-bar {{
          border-top: 1px solid #e2e8f0;
          background: #ffffff;
          padding: 9px 10px;
          display: flex;
          align-items: center;
          gap: 7px;
        }}
        #mg-input {{
          flex: 1;
          background: #f8fafc;
          border: 1px solid #cbd5e1;
          border-radius: 9px;
          padding: 8px 11px;
          color: #0f172a;
          font-size: 12.3px;
          outline: none;
        }}
        #mg-input:focus {{ border-color: #f97316; background: #ffffff; }}
        #mg-send-btn, #mg-reset-btn {{
          width: 34px; height: 34px; border-radius: 9px; border: none; cursor: pointer;
          display: flex; align-items: center; justify-content: center; flex-shrink: 0;
          font-size: 14px; transition: all 0.15s ease;
        }}
        #mg-send-btn {{ background: #f97316; color: #ffffff; font-weight: 700; }}
        #mg-send-btn:hover {{ background: #ea580c; }}
        #mg-reset-btn {{ background: #f1f5f9; color: #062849; border: 1px solid #cbd5e1; }}
        #mg-reset-btn:hover {{ background: #e2e8f0; }}
        .mg-dots {{ display: inline-flex; gap: 4px; align-items: center; padding: 2px 0; }}
        .mg-dots span {{
          width: 6px; height: 6px; border-radius: 50%; background: #f97316;
          animation: mgBounce 1.1s infinite ease-in-out both;
        }}
        .mg-dots span:nth-child(2) {{ animation-delay: 0.16s; }}
        .mg-dots span:nth-child(3) {{ animation-delay: 0.32s; }}
        @keyframes mgBounce {{
          0%, 80%, 100% {{ transform: scale(0.5); opacity: 0.4; }}
          40% {{ transform: scale(1); opacity: 1; }}
        }}
      `;
      doc.head.appendChild(style);

      const root = doc.createElement("div");
      root.id = "mg-float-assistant-root";
      root.innerHTML = `
        <button id="mg-fab-btn" title="Open MachineGuard AI Assistant" aria-label="Open MachineGuard AI Assistant">
          {fab_icon}
          <span id="mg-fab-badge"></span>
        </button>
        <div id="mg-win" role="dialog" aria-label="MachineGuard AI Assistant">
          <div id="mg-win-hdr">
            <div class="mg-hdr-left">
              <div class="mg-avatar-sm">{robot_sm}</div>
              <div>
                <div class="mg-hdr-title">MachineGuard Assistant</div>
                <div class="mg-hdr-sub" id="mg-win-sub"></div>
              </div>
            </div>
            <div class="mg-hdr-actions">
              <button class="mg-icon-btn" id="mg-btn-expand" title="Expand / Compact">⤢</button>
              <button class="mg-icon-btn" id="mg-btn-clear" title="New Conversation">↻</button>
              <button class="mg-icon-btn" id="mg-btn-close" title="Minimize">—</button>
            </div>
          </div>
          <div id="mg-disclaimer-pill">
            MachineGuard Assistant uses live telemetry and screening models. Verify flagged anomalies physically following LOTO safety procedures. Start a new chat for fresh topics.
          </div>
          <div id="mg-msgs"></div>
          <div id="mg-chips">
            <button class="mg-chip" data-q="/summary">Fleet Summary</button>
            <button class="mg-chip" data-q="/models">Model Scores</button>
            <button class="mg-chip" data-q="/alerts">Open Alerts</button>
            <button class="mg-chip" data-q="/spectrum electric_motors">Motor Spectrum</button>
            <button class="mg-chip" data-q="How do I monitor live?">Live Mic Guide</button>
          </div>
          <div id="mg-input-bar">
            <input id="mg-input" type="text" placeholder="Ask MachineGuard AI..." autocomplete="off" />
            <button id="mg-send-btn" title="Send">➤</button>
            <button id="mg-reset-btn" title="New Chat">↻</button>
          </div>
        </div>
      `;
      doc.body.appendChild(root);

      // Attach the interactive controller in the PARENT document's permanent JS realm
      // so Streamlit page reruns (which destroy the iframe) never break event listeners!
      if (!doc.getElementById("mg-float-assistant-controller")) {{
        const ctrlScript = doc.createElement("script");
        ctrlScript.id = "mg-float-assistant-controller";
        ctrlScript.textContent = {ctrl_js_json};
        doc.body.appendChild(ctrlScript);
      }}
    }})();
    </script>
    """
    components.html(html, height=0, width=0)
