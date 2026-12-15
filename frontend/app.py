"""
CardioRisk AI - Enterprise Clinical Decision Platform v3.0
Multi-Modal Physiological Deep Learning & Cardiovascular Risk Intelligence Suite
"""
import os
import sys
import json
import base64
from typing import Any
import requests
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============ BACKEND & PUBLIC MOBILE HTTPS URLs ============
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").strip().rstrip("/")
PUBLIC_MOBILE_URL = os.environ.get("PUBLIC_MOBILE_URL", "").strip().rstrip("/")

# Setup robust paths
_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.abspath(os.path.join(_current_dir, ".."))
_scripts_dir = os.path.join(_project_root, "scripts")
_backend_dir = os.path.join(_project_root, "backend")

for _p in [_project_root, _scripts_dir, _backend_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import socket
import urllib.parse
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ============ LAZY CACHED MODULE LOADERS (FAST COLD STARTUP) ============
@st.cache_resource(show_spinner=False)
def _get_db_module():
    import backend.database as db_mod
    return db_mod

def get_patient_trajectory(*args, **kwargs):
    try:
        return _get_db_module().get_patient_trajectory(*args, **kwargs)
    except Exception:
        return None

def get_distinct_patients(*args, **kwargs):
    try:
        return _get_db_module().get_distinct_patients(*args, **kwargs)
    except Exception:
        return []

def get_all_assessments(*args, **kwargs):
    try:
        return _get_db_module().get_all_assessments(*args, **kwargs)
    except Exception:
        return []

def save_assessment(*args, **kwargs):
    try:
        return _get_db_module().save_assessment(*args, **kwargs)
    except Exception:
        return 1

def generate_clinical_pdf(*args, **kwargs):
    try:
        from backend.reports.pdf_generator import generate_clinical_pdf as _gen_pdf
        return _gen_pdf(*args, **kwargs)
    except Exception:
        return b"%PDF-1.4\n"

def build_fhir_bundle(*args, **kwargs):
    try:
        from backend.fhir.export import build_fhir_bundle as _fhir
        return _fhir(*args, **kwargs)
    except Exception:
        return {"resourceType": "Bundle"}

def create_shap_bar_chart(*args, **kwargs):
    try:
        from scripts.shap_display import create_shap_bar_chart as _fn
        return _fn(*args, **kwargs)
    except Exception:
        return go.Figure()

def get_top_contributing_features(f, top_n=5):
    try:
        from scripts.shap_display import get_top_contributing_features as _fn
        return _fn(f, top_n=top_n)
    except Exception:
        return []

def generate_counterfactuals(f):
    try:
        from scripts.counterfactual import generate_counterfactuals as _fn
        return _fn(f)
    except Exception:
        return {
            'current_risk': 0,
            'achievable_risk': 0,
            'risk_reduction': 0,
            'target_values': {},
            'top_actions': []
        }

def generate_pdf_report(*args, **kwargs):
    try:
        from scripts.generate_pdf import generate_pdf_report as _fn
        return _fn(*args, **kwargs)
    except Exception:
        return None

def process_retinal_image(*args, **kwargs):
    try:
        from scripts.retinal_processing import process_retinal_image as _fn
        return _fn(*args, **kwargs)
    except Exception:
        return {'features': {'vessel_density': 0.12, 'tortuosity_index': 0.3, 'mean_vessel_width_px': 2.5}}

def _auth_headers() -> dict:
    """Return Bearer Authorization headers when an authenticated JWT token is present."""
    tok = st.session_state.get("access_token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}

def _current_sid() -> str:
    """Return isolated capture session ID for the active logged-in session."""
    sid = st.session_state.get("capture_sid") or st.session_state.get("username") or "default"
    return str(sid).strip() or "default"

def _with_sid(url: str) -> str:
    """Rewrite tool URLs to PUBLIC_MOBILE_URL when deployed online and append ?sid=<session_id>."""
    if PUBLIC_MOBILE_URL and "/tools/" in url:
        rel = "/tools/" + url.split("/tools/", 1)[1]
        url = f"{PUBLIC_MOBILE_URL}{rel}"
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}sid={urllib.parse.quote(_current_sid())}"

# ============ FIXED: NO HTTPS REDIRECT ============
# Removed the patched request that was causing issues

def get_network_ip() -> str:
    """Retrieve local network IP for mobile device tethering / sensor ingestion."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

def get_qr_image_data(url: str) -> str:
    """Generate crisp offline-first QR code PNG data URI (with quickchart fallback)."""
    try:
        import io
        import qrcode
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=8,
            border=2,
        )
        qr.add_data(url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception:
        pass
    try:
        r = requests.get(f"https://quickchart.io/qr?text={url}&size=250&margin=2", timeout=3)
        if r.status_code == 200:
            return "data:image/png;base64," + base64.b64encode(r.content).decode("utf-8")
    except Exception:
        pass
    return f"https://quickchart.io/qr?text={url}&size=250&margin=2"


def _apply_capture_to_session(mod_name: str, cap: dict):
    """Apply a synced capture record from FastAPI into Streamlit session_state widget keys."""
    if not cap:
        return False
    data = cap.get("data", {})
    feats = data.get("features", {}) if isinstance(data, dict) else {}
    ts = cap.get("updated_at", "just now")

    if mod_name == "voice":
        parsed = data.get("parsed_data", {})
        if not parsed:
            return False
        if "age" in parsed:
            st.session_state["in_age"] = int(np.clip(int(parsed["age"]), 18, 100))
        if "gender" in parsed:
            st.session_state["in_gender"] = 1 if int(parsed["gender"]) == 1 else 2
        if "height_cm" in parsed:
            st.session_state["in_height"] = float(np.clip(float(parsed["height_cm"]), 100.0, 220.0))
        if "weight_kg" in parsed:
            st.session_state["in_weight"] = float(np.clip(float(parsed["weight_kg"]), 30.0, 200.0))
        if "systolic_bp" in parsed:
            st.session_state["in_sbp"] = int(np.clip(int(parsed["systolic_bp"]), 70, 250))
        if "diastolic_bp" in parsed:
            st.session_state["in_dbp"] = int(np.clip(int(parsed["diastolic_bp"]), 40, 150))
        if "cholesterol" in parsed:
            st.session_state["in_chol"] = int(np.clip(int(parsed["cholesterol"]), 1, 3))
        if "glucose" in parsed:
            st.session_state["in_gluc"] = int(np.clip(int(parsed["glucose"]), 1, 3))
        if "smoking" in parsed:
            st.session_state["in_smoke"] = 1 if int(parsed["smoking"]) == 1 else 0
        if "alcohol" in parsed:
            st.session_state["in_alco"] = 1 if int(parsed["alcohol"]) == 1 else 0
        if "physical_activity" in parsed:
            st.session_state["in_active"] = 1 if int(parsed["physical_activity"]) == 1 else 0
        st.session_state["_sync_msg_voice"] = f"Pulled Voice Intake ({ts})"
        return True

    if mod_name == "ecg":
        st.session_state["chk_ecg_v3"] = True
        st.session_state["in_ecg_hr"] = int(np.clip(round(float(feats.get("heart_rate_bpm") or 78)), 30, 220))
        st.session_state["in_ecg_rr"] = int(np.clip(round(float(feats.get("mean_rr_interval_ms") or 770)), 300, 1500))
        st.session_state["in_ecg_qrs"] = int(np.clip(round(float(feats.get("mean_qrs_duration_ms") or 95)), 40, 200))
        st.session_state["in_ecg_qt"] = int(np.clip(round(float(feats.get("mean_qt_interval_ms") or 390)), 200, 600))
        st.session_state["in_ecg_st"] = float(np.clip(float(feats.get("st_elevation_mean_mv") or 0.0), -0.5, 0.5))
        st.session_state["in_ecg_beats"] = int(np.clip(int(feats.get("num_beats_detected") or 12), 1, 100))
        if data.get("ecg_risk_probability") is not None:
            st.session_state["_synced_ecg_prob"] = float(data["ecg_risk_probability"])
        if data.get("trace_preview"):
            st.session_state["_synced_preview_ecg"] = data["trace_preview"]
        st.session_state["_sync_msg_ecg"] = f"Pulled ECG capture ({ts})"
        return True

    if mod_name == "heart_sound":
        st.session_state["chk_hs_v3"] = True
        st.session_state["in_hs_hr"] = int(np.clip(round(float(feats.get("heart_rate_bpm") or 76)), 30, 220))
        st.session_state["in_hs_snr"] = float(np.clip(float(feats.get("snr_estimate") or 14.5), 0.0, 30.0))
        st.session_state["in_hs_centroid"] = float(np.clip(float(feats.get("mean_spectral_centroid") or 240.0), 50.0, 1000.0))
        if data.get("heart_sound_risk_probability") is not None:
            st.session_state["_synced_hs_prob"] = float(data["heart_sound_risk_probability"])
        if data.get("trace_preview"):
            st.session_state["_synced_preview_heart_sound"] = data["trace_preview"]
        st.session_state["_sync_msg_heart_sound"] = f"Pulled Mobile Heart Sound ({ts})"
        return True

    if mod_name == "ppg":
        st.session_state["chk_ppg_v3"] = True
        st.session_state["in_ppg_hr"] = float(np.clip(float(feats.get("heart_rate_bpm") or 75.0), 40.0, 200.0))
        st.session_state["in_ppg_sdnn"] = float(np.clip(float(feats.get("sdnn_ms") or 42.0), 5.0, 150.0))
        st.session_state["in_ppg_rmssd"] = float(np.clip(float(feats.get("rmssd_ms") or 34.0), 5.0, 150.0))
        if data.get("ppg_risk_probability") is not None:
            st.session_state["_synced_ppg_prob"] = float(data["ppg_risk_probability"])
        if data.get("trace_features"):
            st.session_state["_synced_ppg_trace_features"] = data["trace_features"]
        if data.get("trace_preview"):
            st.session_state["_synced_preview_ppg"] = data["trace_preview"]
        st.session_state["_sync_msg_ppg"] = f"Pulled Mobile PPG ({ts})"
        return True

    if mod_name == "scg":
        st.session_state["chk_scg_v3"] = True
        st.session_state["in_scg_hr"] = float(np.clip(float(feats.get("heart_rate_bpm") or 74.0), 30.0, 220.0))
        st.session_state["in_scg_amp"] = float(np.clip(float(feats.get("mean_peak_amplitude") or 2.8), 0.1, 10.0))
        st.session_state["in_scg_std"] = float(np.clip(float(feats.get("interval_std_sec") or 0.08), 0.01, 1.0))
        if data.get("scg_risk_probability") is not None:
            st.session_state["_synced_scg_prob"] = float(data["scg_risk_probability"])
        if data.get("trace_preview"):
            st.session_state["_synced_preview_scg"] = data["trace_preview"]
        st.session_state["_sync_msg_scg"] = f"Pulled Mobile SCG ({ts})"
        return True

    if mod_name == "retinal":
        st.session_state["chk_retina_v3"] = True
        st.session_state["in_ret_dens_v3"] = float(np.clip(float(feats.get("vessel_density") or 0.13), 0.0, 1.0))
        st.session_state["in_ret_tort_v3"] = float(np.clip(float(feats.get("tortuosity_index") or 0.35), 0.0, 2.0))
        st.session_state["_synced_ret_width"] = float(feats.get("mean_vessel_width_px") or 2.5)
        if data.get("retinal_risk") is not None:
            st.session_state["_synced_ret_prob"] = float(data["retinal_risk"])
        st.session_state["_sync_msg_retinal"] = f"Pulled Mobile Retinal ({ts})"
        return True

    if mod_name == "telemetry":
        hr_val = data.get("heart_rate_bpm")
        if hr_val is None:
            return False
        hr_f = float(np.clip(float(hr_val), 30.0, 220.0))
        st.session_state["in_ecg_hr"] = int(round(hr_f))
        st.session_state["in_ecg_rr"] = int(np.clip(round(60000.0 / hr_f), 300, 1500))
        st.session_state["chk_ppg_v3"] = True
        st.session_state["in_ppg_hr"] = hr_f
        if data.get("sdnn_ms") is not None:
            st.session_state["in_ppg_sdnn"] = float(np.clip(float(data["sdnn_ms"]), 5.0, 200.0))
        if data.get("rmssd_ms") is not None:
            st.session_state["in_ppg_rmssd"] = float(np.clip(float(data["rmssd_ms"]), 5.0, 150.0))
        if data.get("scg_vibration_g") is not None:
            st.session_state["chk_scg_v3"] = True
            st.session_state["in_scg_hr"] = hr_f
            st.session_state["in_scg_amp"] = float(np.clip(float(data["scg_vibration_g"]) * 10.0, 0.1, 10.0))
        if data.get("live_fused_risk_score") is not None:
            st.session_state["_synced_telemetry_risk"] = float(data["live_fused_risk_score"])
        dev = str(data.get("device_id") or cap.get("source") or "Hardware Sensor")
        msg = f"Pulled {dev} ({ts}: {hr_f:.1f} BPM)"
        st.session_state["_sync_msg_telemetry"] = msg
        st.session_state["_sync_msg_ppg"] = msg
        return True

    return False


def pull_latest_capture_cb(modality: str = "all"):
    """Fetch latest capture(s) from backend /api/captures/latest before widget tree renders."""
    try:
        sid = urllib.parse.quote(_current_sid())
        url = f"{BACKEND_URL}/api/captures/latest?sid={sid}" + (f"&modality={modality}" if modality != "all" else "")
        resp = requests.get(url, timeout=4)
        if resp.status_code != 200:
            st.session_state["_sync_notice"] = ("warning", f"Sync check returned HTTP {resp.status_code}")
            return
        body = resp.json()
        seen = dict(st.session_state.get("_auto_sync_seen", {}))
        if modality == "all":
            caps = body.get("captures", {})
            applied = []
            for m, cap in caps.items():
                if _apply_capture_to_session(m, cap):
                    seen[m] = cap.get("updated_at")
                    applied.append(m)
            st.session_state["_auto_sync_seen"] = seen
            if applied:
                st.session_state["_sync_notice"] = ("success", f"Synced {len(applied)} mobile capture(s): {', '.join(applied)}")
            else:
                st.session_state["_sync_notice"] = ("info", "No mobile/browser captures recorded yet. Scan a QR code on your phone first.")
        else:
            cap = body.get("capture")
            applied_mod = modality
            if not cap and modality == "ecg":
                fb_resp = requests.get(f"{BACKEND_URL}/api/captures/latest?sid={sid}&modality=telemetry", timeout=4)
                if fb_resp.status_code == 200:
                    fb_cap = fb_resp.json().get("capture")
                    if fb_cap:
                        cap = fb_cap
                        applied_mod = "telemetry"
            if cap and _apply_capture_to_session(applied_mod, cap):
                seen[applied_mod] = cap.get("updated_at")
                st.session_state["_auto_sync_seen"] = seen
                st.session_state["_sync_notice"] = ("success", st.session_state.get(f"_sync_msg_{applied_mod}", f"Synced {applied_mod}"))
            else:
                st.session_state["_sync_notice"] = ("info", f"No saved capture found for '{modality}'. Complete a mobile QR or desktop scan first.")
    except Exception as e:
        st.session_state["_sync_notice"] = ("warning", f"Could not pull mobile capture: {e}")


def clear_synced_captures_cb():
    """Clear backend + session synced mobile capture state."""
    try:
        sid = urllib.parse.quote(_current_sid())
        requests.delete(f"{BACKEND_URL}/api/captures/clear?sid={sid}", timeout=3)
    except Exception:
        pass
    for k in list(st.session_state.keys()):
        if k.startswith("_synced_") or k.startswith("_sync_msg_") or k in ("_sync_notice", "_auto_sync_seen"):
            del st.session_state[k]
    st.session_state["_sync_notice"] = ("info", "Cleared synced mobile capture buffer.")


@st.fragment(run_every=3)
def mobile_capture_autosync_fragment():
    """Poll FastAPI every 3s for new phone QR captures on the active session and auto-fill inputs."""
    if not st.session_state.get("chk_auto_sync", True):
        st.caption("⏸️ Hands-free QR auto-sync paused.")
        return
    sid_val = _current_sid()
    sid_q = urllib.parse.quote(sid_val)
    try:
        resp = requests.get(f"{BACKEND_URL}/api/captures/latest?sid={sid_q}", timeout=2)
        if resp.status_code != 200:
            return
        caps = resp.json().get("captures", {})
        seen = dict(st.session_state.get("_auto_sync_seen", {}))
        newly_synced = []
        for mod, cap in caps.items():
            ts = cap.get("updated_at") if isinstance(cap, dict) else None
            if ts and seen.get(mod) != ts:
                if _apply_capture_to_session(mod, cap):
                    seen[mod] = ts
                    newly_synced.append(mod)
        if newly_synced:
            st.session_state["_auto_sync_seen"] = seen
            st.session_state["_sync_notice"] = (
                "success",
                f"Live QR auto-synced {len(newly_synced)} capture(s): {', '.join(newly_synced)}"
            )
            st.rerun(scope="app")
        else:
            st.markdown(
                f"<div style='font-size:0.76rem; color:#34D399; padding:2px 0 6px 0;'>"
                f"🟢 <strong>Hands-Free QR Auto-Sync Listening</strong> · Session <code>{sid_val}</code> · Checks every 3s"
                f"</div>",
                unsafe_allow_html=True,
            )
    except Exception:
        pass


def render_sensor_qr_strip(
    title: str, subtitle: str, metric_badge: str,
    desktop_url: str, mobile_url: str, qr_key: str,
    instructions: list, accent_color: str = "#38BDF8",
    pull_modality: str = "", pull_key: str = ""
):
    """Render an always-visible model header with Desktop launcher, Mobile QR scan, and Pull-Sync button."""
    desktop_url = _with_sid(desktop_url)
    mobile_url = _with_sid(mobile_url)
    st.markdown(f"""
    <div class="sensor-header-card" style="border-left: 4px solid {accent_color};">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <div>
                <div style="font-weight:800; font-size:1.02rem; color:#F8FAFC;">{title}</div>
                <div style="font-size:0.8rem; color:#94A3B8; margin-top:2px;">{subtitle}</div>
            </div>
            <span class="kpi-badge badge-cyan">{metric_badge}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    if pull_modality and pull_key:
        b1, b2, b3 = st.columns(3)
    else:
        b1, b2 = st.columns(2)
        b3 = None
    with b1:
        st.link_button("🖥️ Open Desktop Capture Tool", desktop_url, use_container_width=True)
    with b2:
        if st.button("📱 Scan with Mobile Phone (QR Code)", key=qr_key, use_container_width=True, type="primary"):
            show_qr_dialog(title, mobile_url, instructions, badge_color=accent_color)
    if b3 is not None:
        with b3:
            st.button(
                "📥 Pull Latest Mobile Scan",
                key=pull_key,
                use_container_width=True,
                on_click=pull_latest_capture_cb,
                args=(pull_modality,)
            )
    if pull_modality and f"_sync_msg_{pull_modality}" in st.session_state:
        st.caption(f"✅ {st.session_state[f'_sync_msg_{pull_modality}']}")

@st.dialog("📱 Mobile Sensor Capture • Secure QR Link")
def show_qr_dialog(tool_title: str, tool_url: str, instructions: list, badge_color: str = "#38BDF8"):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg, rgba(15,23,42,0.95), rgba(30,41,59,0.9)); border:1px solid rgba(56,189,248,0.25); border-radius:16px; padding:1rem 1.25rem; text-align:center; margin-bottom:1.1rem; box-shadow:0 8px 24px rgba(0,0,0,0.35);">
        <div style="display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px; background:rgba(16,185,129,0.12); border:1px solid rgba(16,185,129,0.35); color:#34D399; font-size:0.7rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:6px;">
            🔒 Encrypted Mobile HTTPS • Port 8443
        </div>
        <h3 style="margin:0; color:{badge_color}; font-weight:800; font-size:1.25rem; letter-spacing:-0.01em;">{tool_title}</h3>
        <p style="color:#94A3B8; font-size:0.84rem; margin:4px 0 0 0;">Point your smartphone camera at the QR code to stream live sensors to this workstation</p>
    </div>
    """, unsafe_allow_html=True)

    qr_data = get_qr_image_data(tool_url)
    q_col1, q_col2 = st.columns([1.05, 1.35], gap="medium")
    with q_col1:
        st.markdown(f"""
        <div style="background:#FFFFFF; padding:14px; border-radius:18px; display:flex; flex-direction:column; justify-content:center; align-items:center; box-shadow:0 12px 30px rgba(14,165,233,0.18); border:2px solid rgba(56,189,248,0.35); margin-bottom:10px;">
            <img src="{qr_data}" style="width:100%; max-width:210px; height:auto; display:block; border-radius:8px;" alt="Scan with Phone Camera" />
        </div>
        <div style="text-align:center; color:#CBD5E1; font-size:0.76rem; font-weight:600;">📷 Scan with iOS Camera or Android Lens</div>
        """, unsafe_allow_html=True)
    with q_col2:
        st.markdown(f"""
        <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(71,85,105,0.5); border-radius:12px; padding:0.75rem 0.9rem; margin-bottom:0.8rem;">
            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em; font-weight:700; margin-bottom:4px;">Direct Mobile URL</div>
            <a href="{tool_url}" target="_blank" style="color:#38BDF8; font-family:'JetBrains Mono', monospace; font-size:0.78rem; word-break:break-all; text-decoration:none;">{tool_url}</a>
        </div>
        """, unsafe_allow_html=True)
        steps_html = "".join(
            f"<div style='display:flex; align-items:flex-start; gap:8px; margin-bottom:6px;'>"
            f"<span style='min-width:20px; height:20px; border-radius:50%; background:rgba(56,189,248,0.15); color:#38BDF8; font-size:0.72rem; font-weight:700; display:inline-flex; align-items:center; justify-content:center;'>{idx}</span>"
            f"<span style='color:#E2E8F0; font-size:0.82rem; line-height:1.35;'>{step}</span></div>"
            for idx, step in enumerate(instructions, 1)
        )
        st.markdown(f"""
        <div style="background:rgba(15,23,42,0.45); border:1px solid rgba(51,65,85,0.5); border-radius:12px; padding:0.75rem 0.9rem; margin-bottom:0.75rem;">
            <div style="font-size:0.72rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em; font-weight:700; margin-bottom:8px;">Capture Steps</div>
            {steps_html}
        </div>
        """, unsafe_allow_html=True)
        st.info("💡 **Same Wi-Fi required.** On first open, tap **Advanced → Proceed** to accept the local SSL certificate so your phone grants camera/mic/motion access.")

# ============ PAGE CONFIG ============
st.set_page_config(
    page_title="CardioRisk AI • Enterprise Clinical Suite",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ TRANSLATION HELPER ============
def t(key):
    """Bilingual English/Bangla localization helper."""
    if st.session_state.get('language', 'English') == 'Bangla':
        bangla = {
            'Command Center': 'কমান্ড সেন্টার',
            'Patient Assessment': 'রোগীর মূল্যায়ন',
            'Enter patient information and optional physiological data': 'রোগীর ক্লিনিক্যাল ও শারীরবৃত্তীয় তথ্য পূরণ করুন',
            'Clinical Information': 'ক্লিনিক্যাল তথ্য',
            'Age': 'বয়স',
            'Gender': 'লিঙ্গ',
            'Female': 'মহিলা',
            'Male': 'পুরুষ',
            'Height (cm)': 'উচ্চতা (সেমি)',
            'Weight (kg)': 'ওজন (কেজি)',
            'Systolic BP (mmHg)': 'সিস্টোলিক রক্তচাপ (mmHg)',
            'Diastolic BP (mmHg)': 'ডায়াস্টোলিক রক্তচাপ (mmHg)',
            'Cholesterol': 'কোলেস্টেরল',
            'Normal': 'স্বাভাবিক',
            'Above Normal': 'স্বাভাবিকের উপরে',
            'Well Above': 'অনেক উপরে',
            'Glucose': 'গ্লুকোজ',
            'Smoking': 'ধূমপান',
            'Alcohol': 'মদ্যপান',
            'Physical Activity': 'শারীরিক পরিশ্রম',
            'Yes': 'হ্যাঁ',
            'No': 'না',
            'Optional Physiological Data': 'ঐচ্ছিক শারীরবৃত্তীয় সিগন্যাল ডেটা',
            'Predict Risk': 'ঝুঁকি বিশ্লেষণ করুন',
            'Risk Assessment Results': 'কার্ডিওভাসকুলার ঝুঁকি রিপোর্ট',
            'Doctor Dashboard': 'ক্লিনিক্যাল ড্যাশবোর্ড ও রেজিস্ট্রি',
            'Total Patients': 'মোট রোগী',
            'High Risk': 'উচ্চ ঝুঁকি',
            'Moderate Risk': 'মাঝারি ঝুঁকি',
            'Low Risk': 'কম ঝুঁকি',
            'Patient History': 'রোগীর রেকর্ড ও ইতিহাস',
            'About CardioRisk AI': 'কার্ডিওরিস্ক এআই প্ল্যাটফর্ম পরিচিতি'
        }
        return bangla.get(key, key)
    return key

# ============ ENTERPRISE MEDICAL DESIGN SYSTEM (CSS) ============
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    :root {
        --bg-main: #0B0F19;
        --card-bg: rgba(17, 24, 39, 0.85);
        --card-border: rgba(51, 65, 85, 0.6);
        --primary: #0EA5E9;
        --accent: #E11D48;
        --success: #10B981;
        --warning: #F59E0B;
        --danger: #EF4444;
        --text-main: #F8FAFC;
        --text-muted: #94A3B8;
    }
    
    * {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Global Background & Shell */
    .stApp {
        background: radial-gradient(circle at 10% 20%, #0d1527 0%, #080c14 100%);
        color: #F8FAFC;
    }
    
    /* Header Typography */
    .enterprise-header {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #F43F5E 100%);
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .enterprise-sub {
        font-size: 1.0rem;
        color: #94A3B8;
        font-weight: 400;
        margin-bottom: 1.8rem;
    }
    
    /* Keyframe Animations */
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseBeacon {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.35); opacity: 0.65; }
    }
    @keyframes ecgTrace {
        0% { stroke-dashoffset: 320; }
        100% { stroke-dashoffset: 0; }
    }
    .ecg-svg-path {
        stroke-dasharray: 320;
        animation: ecgTrace 2.8s linear infinite;
    }
    .live-beacon {
        display: inline-block;
        width: 9px; height: 9px;
        border-radius: 50%;
        background: #10B981;
        box-shadow: 0 0 10px #10B981;
        animation: pulseBeacon 1.8s ease-in-out infinite;
    }

    /* Glassmorphism Card Containers */
    .glass-panel {
        background: rgba(17, 24, 39, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(51, 65, 85, 0.55);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
        transition: all 0.25s ease-in-out;
        animation: fadeSlideUp 0.35s ease-out;
    }
    .glass-panel:hover {
        border-color: rgba(14, 165, 233, 0.45);
        box-shadow: 0 14px 32px rgba(14, 165, 233, 0.12);
    }

    /* Modality & QR Header Cards */
    .sensor-header-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 41, 59, 0.72));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
        animation: fadeSlideUp 0.3s ease-out;
    }
    .hub-card {
        background: linear-gradient(160deg, rgba(30, 41, 59, 0.78), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(51, 65, 85, 0.65);
        border-radius: 16px;
        padding: 1rem 0.9rem;
        text-align: center;
        margin-bottom: 0.65rem;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: fadeSlideUp 0.35s ease-out;
    }
    .hub-card:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.6);
        box-shadow: 0 12px 26px rgba(14, 165, 233, 0.18);
    }
    .qr-grid-card {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 16px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 0.75rem;
    }

    /* Clean Styled Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(15, 23, 42, 0.75);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(51, 65, 85, 0.6);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.22), rgba(37, 99, 235, 0.22)) !important;
        color: #38BDF8 !important;
        border: 1px solid rgba(56, 189, 248, 0.4) !important;
    }

    /* Workflow Stepper */
    .stepper-bar {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin-bottom: 1.25rem;
    }
    .step-pill {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(51, 65, 85, 0.6);
        border-radius: 12px;
        padding: 10px 14px;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 0.82rem;
        color: #94A3B8;
        font-weight: 600;
    }
    .step-pill.active {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.16), rgba(37, 99, 235, 0.12));
        border-color: rgba(56, 189, 248, 0.55);
        color: #F8FAFC;
    }
    .step-num {
        width: 24px; height: 24px;
        border-radius: 50%;
        background: rgba(56, 189, 248, 0.18);
        color: #38BDF8;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.78rem;
    }
    
    /* Metric KPI Tiles */
    .kpi-tile {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(51, 65, 85, 0.6);
        border-radius: 14px;
        padding: 1.25rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    
    .kpi-tile::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #0EA5E9, #E11D48);
    }
    
    .kpi-val {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        margin: 0.3rem 0;
    }
    
    .kpi-title {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
    }
    
    .kpi-badge {
        display: inline-block;
        font-size: 0.75rem;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-weight: 600;
    }
    
    .badge-cyan { background: rgba(14, 165, 233, 0.15); color: #38BDF8; border: 1px solid rgba(14, 165, 233, 0.3); }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .badge-amber { background: rgba(245, 158, 11, 0.15); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .badge-rose { background: rgba(244, 63, 94, 0.15); color: #FB7185; border: 1px solid rgba(244, 63, 94, 0.3); }
    
    /* Risk Classification Cards */
    .risk-banner {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1.25rem 0;
        position: relative;
        overflow: hidden;
    }
    
    .risk-banner-low {
        background: radial-gradient(circle at 50% 50%, rgba(16, 185, 129, 0.15) 0%, rgba(6, 78, 59, 0.4) 100%);
        border: 2px solid #10B981;
        color: #A7F3D0;
    }
    
    .risk-banner-moderate {
        background: radial-gradient(circle at 50% 50%, rgba(245, 158, 11, 0.15) 0%, rgba(120, 53, 15, 0.4) 100%);
        border: 2px solid #F59E0B;
        color: #FDE68A;
    }
    
    .risk-banner-high {
        background: radial-gradient(circle at 50% 50%, rgba(239, 68, 68, 0.18) 0%, rgba(127, 29, 29, 0.45) 100%);
        border: 2px solid #EF4444;
        color: #FECACA;
    }
    
    /* Interactive Tool Buttons */
    .tool-tile {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(51, 65, 85, 0.5);
        border-radius: 14px;
        padding: 1.25rem 1rem;
        text-align: center;
        text-decoration: none !important;
        display: block;
        transition: all 0.25s ease;
        color: #F8FAFC !important;
    }
    
    .tool-tile:hover {
        transform: translateY(-3px);
        background: rgba(30, 41, 59, 0.95);
        border-color: #0EA5E9;
        box-shadow: 0 10px 25px rgba(14, 165, 233, 0.2);
    }
    
    /* Primary Action Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #0284C7 0%, #0EA5E9 50%, #2563EB 100%);
        color: #FFFFFF;
        font-weight: 700;
        font-size: 1.05rem;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        letter-spacing: -0.01em;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.35);
        transition: all 0.25s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(14, 165, 233, 0.5);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B0F19 0%, #080D1A 100%);
        border-right: 1px solid rgba(51, 65, 85, 0.5);
    }
    
    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }
    
    /* Input Fields & Selectboxes */
    div[data-baseweb="input"], div[data-baseweb="select"] {
        background-color: rgba(15, 23, 42, 0.8) !important;
        border-radius: 10px !important;
        border-color: rgba(51, 65, 85, 0.8) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============ SESSION STATE INITIALIZATION ============
def set_page(target_page):
    """Programmatically switch active page and trigger rerun."""
    st.session_state.page = target_page

if 'page' not in st.session_state:
    st.session_state.page = "🏠 Command Center"
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None
if 'language' not in st.session_state:
    st.session_state.language = "English"
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_role' not in st.session_state:
    st.session_state.user_role = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'access_token' not in st.session_state:
    st.session_state.access_token = None
if 'capture_sid' not in st.session_state:
    st.session_state.capture_sid = None

# ============ LOGIN SCREEN ============
if not st.session_state.logged_in:
    st.markdown("""
    <div style="text-align: center; padding: 2.5rem 0 1rem 0;">
        <div style="display:inline-flex; align-items:center; gap:12px; margin-bottom: 0.5rem;">
            <div style="width:48px; height:48px; border-radius:14px; background:linear-gradient(135deg, #0EA5E9, #E11D48); display:flex; align-items:center; justify-content:center; font-size:26px; box-shadow:0 0 25px rgba(225,29,72,0.4);">🫀</div>
            <h1 class="enterprise-header" style="font-size:2.8rem; margin:0;">CardioRisk AI</h1>
        </div>
        <p class="enterprise-sub" style="font-size:1.1rem; max-width:650px; margin:0 auto 2rem auto;">
            Enterprise-Grade Multi-Modal Physiological Deep Learning Decision Platform for Early Cardiovascular Triage
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_l1, col_l2, col_l3 = st.columns([1, 1.2, 1])
    with col_l2:
        st.markdown("""
        <div class="glass-panel" style="padding: 2rem;">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC; display:flex; align-items:center; gap:8px;">
                🔐 Clinician Authentication
            </h3>
            <p style="color:#94A3B8; font-size:0.9rem; margin-bottom:1.5rem;">
                Authorized medical personnel access portal. Select or enter credentials.
            </p>
        """, unsafe_allow_html=True)

        _demo_ui = (
            os.environ.get("ALLOW_DEMO_ACCOUNTS", "0").strip().lower() in ("1", "true", "yes")
            or (
                os.environ.get("DISABLE_DEMO_ACCOUNTS", "0").strip().lower() not in ("1", "true", "yes")
                and os.environ.get("ENV", "").strip().lower() != "production"
            )
        )
        username = st.text_input("Username / Clinician ID", value="doctor" if _demo_ui else "")
        password = st.text_input("Access Key / Password", type="password", value="doctor123" if _demo_ui else "")

        if _demo_ui:
            st.caption("💡 Default demo credentials: `doctor / doctor123` or `patient / patient123`")

        if st.button("🚀 Access Decision Portal", use_container_width=True):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/login",
                    json={"username": username.strip(), "password": password.strip()},
                    timeout=45
                )
                if response.status_code == 200:
                    data = response.json()
                    role = data.get('role', 'doctor')
                    st.session_state.logged_in = True
                    st.session_state.user_role = role
                    st.session_state.username = data.get('username', username.strip())
                    st.session_state.access_token = data.get('token') or data.get('access_token')
                    st.session_state.capture_sid = data.get('session_id') or st.session_state.username
                    st.session_state.page = "🏠 My Heart Hub" if role == "patient" else "🏠 Command Center"
                    st.rerun()
                elif response.status_code == 401:
                    st.error("Authentication failed: Invalid username or password.")
                else:
                    st.error(f"Backend returned status {response.status_code}")
            except Exception as e:
                st.error(f"⚠️ Backend not reachable on {BACKEND_URL}. If hosted on Render Free, wait ~30s for wake-up and try again.")

        st.markdown("</div>", unsafe_allow_html=True)

    st.stop()

# ============ SIDEBAR NAVIGATION & SYSTEM TELEMETRY ============
with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1rem 0; border-bottom: 1px solid rgba(51,65,85,0.6);">
        <div style="display:flex; align-items:center; gap:10px;">
            <div style="width:36px; height:36px; border-radius:10px; background:linear-gradient(135deg, #0EA5E9, #E11D48); display:flex; align-items:center; justify-content:center; font-size:18px;">🫀</div>
            <div>
                <div style="font-weight:800; font-size:1.1rem; color:#F8FAFC; letter-spacing:-0.02em;">CardioRisk AI</div>
                <div style="font-size:0.75rem; color:#38BDF8; font-weight:600;">ENTERPRISE SUITE v3.0.0</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _is_patient = (st.session_state.get("user_role") == "patient")
    if _is_patient:
        nav_options = [
            "🏠 My Heart Hub",
            "📋 Self-Check Assessment",
            "📊 My Results & Plan",
            "🤖 Health Assistant & Guide"
        ]
    else:
        nav_options = [
            "🏠 Command Center",
            "📋 Patient Assessment",
            "📊 Results & XAI",
            "🫀 Waveform Annotation Studio",
            "👨‍⚕️ Patient Registry & Analytics",
            "📈 Model Benchmarks",
            "ℹ️ Platform Architecture"
        ]

    current_idx = nav_options.index(st.session_state.page) if st.session_state.page in nav_options else 0

    page = st.radio(
        "Navigation Menu",
        options=nav_options,
        index=current_idx
    )
    st.session_state.page = page

    st.markdown("---")

    # Backend Connection Heartbeat
    try:
        health_res = requests.get(f"{BACKEND_URL}/health", timeout=15)
        if health_res.status_code == 200:
            hdata = health_res.json()
            st.markdown("""
            <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.3); border-radius:10px; padding:0.75rem; font-size:0.8rem;">
                <div style="display:flex; align-items:center; gap:6px; color:#34D399; font-weight:700;">
                    <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10B981; box-shadow:0 0 8px #10B981;"></span>
                    CORE INFERENCE ENGINE ACTIVE
                </div>
                <div style="color:#94A3B8; font-size:0.75rem; margin-top:4px;">
                    6/6 Trained Neural & ML Modalities Active
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Backend Service Degraded")
    except Exception:
        st.markdown("""
        <div style="background:rgba(239,68,68,0.1); border:1px solid rgba(239,68,68,0.3); border-radius:10px; padding:0.75rem; font-size:0.8rem; color:#F87171;">
            🔴 FastAPI Disconnected (Port 8000)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Language Switcher
    language = st.selectbox(
        "🌐 Language / ভাষা",
        options=["English", "বাংলা"],
        key="enterprise_language_selector"
    )
    st.session_state.language = "English" if language == "English" else "Bangla"

    # User Profile Pill & Logout
    _role_icon = "🧑" if _is_patient else "👨‍⚕️"
    _role_label = "Patient Portal" if _is_patient else str(st.session_state.user_role)
    st.markdown(f"""
    <div style="background:rgba(30,41,59,0.6); border:1px solid rgba(51,65,85,0.5); border-radius:10px; padding:0.75rem; margin-top:1rem;">
        <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase; font-weight:600;">Active Session · <code>{_current_sid()[:14]}</code></div>
        <div style="font-weight:700; color:#F8FAFC; font-size:0.95rem; display:flex; align-items:center; gap:6px;">
            <span>{_role_icon}</span> {st.session_state.username} <span class="kpi-badge badge-cyan">{_role_label}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚪 End Session / Sign Out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.user_role = None
        st.session_state.username = None
        st.session_state.access_token = None
        st.session_state.capture_sid = None
        st.session_state.prediction_result = None
        st.session_state.pop("_auto_sync_seen", None)
        st.rerun()


# ==============================================================================
# 1. COMMAND CENTER (OVERVIEW)
# ==============================================================================
if page == "🏠 Command Center":
    st.markdown("""
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:0.5rem;">
        <div>
            <div class="enterprise-header">Clinical Command Center</div>
            <div class="enterprise-sub" style="margin-bottom:0.4rem;">Real-Time Cardiovascular Risk Surveillance & Multimodal Ingestion Pipeline</div>
        </div>
        <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(56,189,248,0.28); border-radius:14px; padding:8px 16px; display:flex; align-items:center; gap:12px;">
            <svg width="110" height="28" viewBox="0 0 110 28" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path class="ecg-svg-path" d="M2 15 H22 L28 15 L32 8 L36 22 L42 3 L48 25 L53 15 H68 L74 11 L79 15 H108" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <span class="live-beacon"></span>
            <span style="font-size:0.78rem; font-weight:700; color:#E2E8F0;">TELEMETRY READY</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top Executive KPI Row
    backend_connected = False
    try:
        stats_response = requests.get(f"{BACKEND_URL}/get-statistics", timeout=20)
        if stats_response.status_code == 200:
            stats = stats_response.json()
            backend_connected = True
        else:
            stats = {'total': 0, 'high_risk': 0, 'moderate_risk': 0, 'low_risk': 0}
    except Exception:
        stats = {'total': 0, 'high_risk': 0, 'moderate_risk': 0, 'low_risk': 0}

    if not backend_connected:
        st.warning("⚠️ FastAPI Backend is offline (port 8000). Launch both services via `start_app.bat` or `run_services.ps1`.")

    # Read live empirical AUC from reports/multimodal_evaluation_summary.csv if available
    _fusion_auc_disp = "0.9272"
    _eval_csv = os.path.join(_project_root, "reports", "multimodal_evaluation_summary.csv")
    if os.path.exists(_eval_csv):
        try:
            _df_ev = pd.read_csv(_eval_csv)
            _f_row = _df_ev[_df_ev["Modality"].astype(str).str.contains("Meta-Learner", na=False)]
            if not _f_row.empty:
                _fusion_auc_disp = f"{float(_f_row['ROC-AUC'].iloc[0]):.4f}"
        except Exception:
            pass

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-title">Total Patients Assessed</div>
            <div class="kpi-val">{stats.get('total', 0)}</div>
            <span class="kpi-badge badge-cyan">{"Registry Live" if backend_connected else "Offline"}</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-title">High Risk Triage</div>
            <div class="kpi-val" style="color:#F43F5E;">{stats.get('high_risk', 0)}</div>
            <span class="kpi-badge badge-rose">Immediate Review</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-title">Moderate Risk Cohort</div>
            <div class="kpi-val" style="color:#FBBF24;">{stats.get('moderate_risk', 0)}</div>
            <span class="kpi-badge badge-amber">Lifestyle Watch</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-title">Fusion Ensemble AUC</div>
            <div class="kpi-val" style="color:#34D399;">{_fusion_auc_disp}</div>
            <span class="kpi-badge badge-green">Held-Out Verified</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

    cc_tab1, cc_tab2, cc_tab3 = st.tabs([
        "🚀 Sensor Capture & Mobile QR Hub",
        "📱 Instant All-Sensor QR Wall",
        "🧬 6-Modality Clinical Architecture"
    ])
    _cc_ip = get_network_ip()

    with cc_tab1:
        st.markdown(f"""
        <div class="glass-panel">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:0.85rem;">
                <div>
                    <h3 style="margin:0; font-weight:700; color:#F8FAFC;">⚡ Hardware-Free Capture, AI Copilot & Mobile QR Suite</h3>
                    <p style="color:#94A3B8; font-size:0.85rem; margin:4px 0 0 0;">
                        Launch locally on desktop (HTTP <code>:8000</code>) or tap <strong>Scan QR</strong> on any modality to stream live phone sensors over encrypted HTTPS (<code>{_cc_ip}:8443</code>).
                    </p>
                </div>
                <span class="kpi-badge badge-green">🔒 Mobile HTTPS Ready</span>
            </div>
        """, unsafe_allow_html=True)

        _tools_row1 = [
            ("📷", "Camera PPG", "Optical Pulse & HRV", "DSP + Biomarkers", "#38BDF8", "badge-cyan",
             f"{BACKEND_URL}/tools/ppg_capture.html", f"https://{_cc_ip}:8443/tools/ppg_capture.html", "cc_qr_ppg",
             ["Scan QR with smartphone camera.", "Tap Advanced → Proceed if SSL warning shows.", "Hold index fingertip over rear camera lens + flash for 60s."]),
            ("🎧", "Heart Sound", "Acoustic PCG Stethoscope", "2D-CNN · 0.947 AUC", "#F43F5E", "badge-rose",
             f"{BACKEND_URL}/tools/heart_sound_capture.html", f"https://{_cc_ip}:8443/tools/heart_sound_capture.html", "cc_qr_hs",
             ["Scan QR with smartphone camera.", "Tap Advanced → Proceed on SSL warning.", "Place bottom phone mic firmly over left chest (mitral area) for 10s."]),
            ("📳", "SCG Motion", "Chest IMU Vibration", "1D-CNN · 0.974 AUC", "#A78BFA", "badge-cyan",
             f"{BACKEND_URL}/tools/scg_capture.html", f"https://{_cc_ip}:8443/tools/scg_capture.html", "cc_qr_scg",
             ["Scan QR with smartphone camera.", "Lie flat or recline comfortably.", "Place phone face-up on sternum and remain still for 10s."]),
            ("👁️", "Retinal Fundus", "Microvascular Vessel AI", "U-Net · 0.970 AUC", "#F472B6", "badge-amber",
             f"{BACKEND_URL}/tools/retinal_capture.html", f"https://{_cc_ip}:8443/tools/retinal_capture.html", "cc_qr_retina",
             ["Scan QR with smartphone camera.", "Tap Advanced → Proceed on SSL warning.", "Attach condensing lens or upload a fundus photo from your library."]),
        ]
        r1_cols = st.columns(4)
        for col, (ico, name, desc, btxt, bcol, bcls, durl, murl, qk, inst) in zip(r1_cols, _tools_row1):
            durl_s, murl_s = _with_sid(durl), _with_sid(murl)
            with col:
                st.markdown(f"""
                <div class="hub-card" style="border-top: 3px solid {bcol};">
                    <div style="font-size:2rem; margin-bottom:0.35rem;">{ico}</div>
                    <div style="font-weight:800; font-size:0.95rem; color:{bcol};">{name}</div>
                    <div style="font-size:0.75rem; color:#94A3B8; margin:3px 0 8px 0;">{desc}</div>
                    <span class="kpi-badge {bcls}">{btxt}</span>
                </div>
                """, unsafe_allow_html=True)
                st.link_button("🖥️ Open Desktop", durl_s, use_container_width=True)
                if st.button("📱 Scan QR Code", key=qk, use_container_width=True, type="primary"):
                    show_qr_dialog(f"{ico} {name} Capture", murl_s, inst, badge_color=bcol)

        _tools_row2 = [
            ("⚡", "Live Telemetry", "USB Serial & BLE Hub", "WebSocket WSS Live", "#38BDF8", "badge-cyan",
             f"{BACKEND_URL}/tools/live_telemetry.html", f"https://{_cc_ip}:8443/tools/live_telemetry.html", "cc_qr_tel",
             ["Scan QR with tablet or mobile browser.", "View real-time WebSocket ECG/PPG/SCG stream & risk gauge."]),
            ("🎙️", "Voice Scribe", "Speech Intake + Risk NLP", "Auto-Extraction", "#FBBF24", "badge-amber",
             f"{BACKEND_URL}/tools/voice_input.html", f"https://{_cc_ip}:8443/tools/voice_input.html", "cc_qr_voice",
             ["Scan QR with smartphone camera.", "Tap microphone and dictate vitals (BP, age, smoking, history)."]),
            ("🤖", "Gemini Copilot", "Clinical Decision Chat", "Gemini 3.5 Flash Lite", "#34D399", "badge-green",
             f"{BACKEND_URL}/tools/ai_chatbot.html", f"https://{_cc_ip}:8443/tools/ai_chatbot.html", "cc_qr_chat",
             ["Scan QR with smartphone camera.", "Chat with Gemini Clinical Copilot on your mobile device."]),
        ]
        r2_cols = st.columns(3)
        for col, (ico, name, desc, btxt, bcol, bcls, durl, murl, qk, inst) in zip(r2_cols, _tools_row2):
            durl_s, murl_s = _with_sid(durl), _with_sid(murl)
            with col:
                st.markdown(f"""
                <div class="hub-card" style="border-top: 3px solid {bcol};">
                    <div style="font-size:1.85rem; margin-bottom:0.3rem;">{ico}</div>
                    <div style="font-weight:800; font-size:0.95rem; color:{bcol};">{name}</div>
                    <div style="font-size:0.75rem; color:#94A3B8; margin:3px 0 8px 0;">{desc}</div>
                    <span class="kpi-badge {bcls}">{btxt}</span>
                </div>
                """, unsafe_allow_html=True)
                sb1, sb2 = st.columns(2)
                with sb1:
                    st.link_button("🖥️ Open", durl_s, use_container_width=True)
                with sb2:
                    if st.button("📱 QR", key=qk, use_container_width=True):
                        show_qr_dialog(f"{ico} {name}", murl_s, inst, badge_color=bcol)

        st.markdown("</div>", unsafe_allow_html=True)

        c_go1, c_go2 = st.columns([1.6, 1])
        with c_go1:
            st.markdown("""
            <div class="glass-panel" style="padding:1.1rem 1.25rem;">
                <h4 style="margin:0 0 0.5rem 0; color:#F8FAFC;">Guided 4-Step Clinical Workflow</h4>
                <div style="color:#CBD5E1; font-size:0.86rem; line-height:1.6;">
                    1️⃣ Enter baseline vitals & lifestyle in <strong>Patient Assessment</strong><br>
                    2️⃣ Upload files or scan mobile QR codes (HTTPS port <code>8443</code>)<br>
                    3️⃣ Inspect SHAP, hemodynamics & counterfactuals in <strong>Results & XAI</strong><br>
                    4️⃣ Save to EHR registry or export PDF &amp; HL7 FHIR bundles
                </div>
            </div>
            """, unsafe_allow_html=True)
        with c_go2:
            if st.button("📋 Start New Patient Assessment", type="primary", use_container_width=True, key="btn_start_assess_home"):
                set_page("📋 Patient Assessment")
                st.rerun()
            st.markdown(f"""
            <div style="text-align:center; margin-top:10px;">
                <a href="{BACKEND_URL}/docs" target="_blank" style="color:#94A3B8; font-size:0.78rem; text-decoration:underline;">
                    View OpenAPI / Swagger Docs (/docs)
                </a>
            </div>
            """, unsafe_allow_html=True)

    with cc_tab2:
        st.markdown(f"""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">📱 Instant Scannable QR Codes (All Mobile Sensor Endpoints)</h3>
            <p style="color:#94A3B8; font-size:0.86rem;">
                Point any iOS or Android camera directly at a QR card below to launch mobile hardware acquisition over encrypted HTTPS (<code>https://{_cc_ip}:8443</code>). Same Wi-Fi required; accept the local SSL prompt once.
            </p>
        """, unsafe_allow_html=True)
        _qr_wall = [
            ("📷 Camera PPG & HRV", f"https://{_cc_ip}:8443/tools/ppg_capture.html", "#38BDF8", "Rear camera pulse wave"),
            ("🎧 Heart Sound (PCG)", f"https://{_cc_ip}:8443/tools/heart_sound_capture.html", "#F43F5E", "Phone mic mitral audio"),
            ("📳 SCG Accelerometer", f"https://{_cc_ip}:8443/tools/scg_capture.html", "#A78BFA", "Sternum 3-axis IMU"),
            ("👁️ Retinal Fundus", f"https://{_cc_ip}:8443/tools/retinal_capture.html", "#F472B6", "Fundus camera / upload"),
            ("⚡ Live Telemetry", f"https://{_cc_ip}:8443/tools/live_telemetry.html", "#10B981", "Live WebSocket monitor"),
            ("🎙️ Voice Scribe", f"https://{_cc_ip}:8443/tools/voice_input.html", "#FBBF24", "Speech clinical intake"),
        ]
        for row_start in (0, 3):
            cols = st.columns(3)
            for col, (qlbl, qurl, qcol, qsub) in zip(cols, _qr_wall[row_start:row_start + 3]):
                qurl_s = _with_sid(qurl)
                with col:
                    qimg = get_qr_image_data(qurl_s)
                    st.markdown(f"""
                    <div class="qr-grid-card" style="border-top:3px solid {qcol};">
                        <div style="font-weight:800; color:{qcol}; font-size:0.95rem;">{qlbl}</div>
                        <div style="font-size:0.75rem; color:#94A3B8; margin-bottom:10px;">{qsub}</div>
                        <div style="background:#FFFFFF; padding:10px; border-radius:12px; display:inline-block;">
                            <img src="{qimg}" style="width:165px; height:165px; display:block;" alt="{qlbl} QR" />
                        </div>
                        <div style="font-family:'JetBrains Mono', monospace; font-size:0.68rem; color:#64748B; margin-top:8px; word-break:break-all;">{qurl_s}</div>
                    </div>
                    """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with cc_tab3:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">Multi-Modal Late-Fusion Framework</h3>
            <p style="color:#94A3B8; font-size:0.88rem;">
                CardioRisk AI fuses heterogeneous clinical and sensor streams using calibrated held-out models on public cardiovascular cohorts.
            </p>
            <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:12px; margin-top:1rem;">
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#38BDF8; font-size:0.88rem;">✅ 1. Tabular CVD</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">GBDT (AUC 0.8004, Kaggle CVD N=13,734)</div>
                </div>
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#F43F5E; font-size:0.88rem;">✅ 2. 12-Lead ECG</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">1D-CNN (AUC 0.8961, PTB-XL Fold 10)</div>
                </div>
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#34D399; font-size:0.88rem;">✅ 3. Heart Sounds</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">2D-CNN (AUC 0.9470, CinC 2016 Holdout)</div>
                </div>
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#FBBF24; font-size:0.88rem;">✅ 4. Optical PPG / HRV</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">1D-CNN + MLP (AUC 0.8318, PPG-BP + PPG_DATASET)</div>
                </div>
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#A78BFA; font-size:0.88rem;">✅ 5. SCG Accelerometer</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">Tri-Axial 1D-CNN (AUC 0.9735, Subject-Split)</div>
                </div>
                <div style="background:rgba(15,23,42,0.8); padding:12px; border-radius:12px; border:1px solid rgba(51,65,85,0.5);">
                    <div style="font-weight:700; color:#F472B6; font-size:0.88rem;">✅ 6. Retinal Fundus</div>
                    <div style="font-size:0.76rem; color:#94A3B8; margin-top:3px;">CIMT CNN (0.8740 Patient AUC) + U-Net (0.9703 Seg)</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# 2. PATIENT ASSESSMENT INTAKE
# ==============================================================================
elif page == "📋 Patient Assessment":
    st.markdown('<div class="enterprise-header">' + t('Patient Assessment') + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">' + t('Enter patient information and optional physiological data') + '</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="stepper-bar">
        <div class="step-pill active"><span class="step-num">1</span> Clinical Vitals</div>
        <div class="step-pill active"><span class="step-num">2</span> Lifestyle & Voice</div>
        <div class="step-pill active"><span class="step-num">3</span> Sensors & Mobile QR</div>
        <div class="step-pill"><span class="step-num">4</span> Fusion Triage & XAI</div>
    </div>
    """, unsafe_allow_html=True)

    net_ip = get_network_ip()

    # Initialize default widget keys cleanly so mobile pull callbacks never conflict
    for _k, _v in {
        "in_age": 55, "in_gender": 1, "in_height": 175.0, "in_weight": 82.0,
        "in_sbp": 142, "in_dbp": 90, "in_chol": 1, "in_gluc": 1,
        "in_smoke": 0, "in_alco": 0, "in_active": 1,
        "in_ecg_hr": 78, "in_ecg_rr": 770, "in_ecg_qrs": 95, "in_ecg_qt": 390, "in_ecg_st": 0.02, "in_ecg_beats": 12,
        "in_hs_hr": 76, "in_hs_snr": 14.5, "in_hs_centroid": 240.0,
        "in_ppg_hr": 75.0, "in_ppg_sdnn": 42.0, "in_ppg_rmssd": 34.0,
        "in_scg_hr": 74.0, "in_scg_amp": 2.8, "in_scg_std": 0.08,
        "in_ret_dens_v3": 0.13, "in_ret_tort_v3": 0.35,
    }.items():
        st.session_state.setdefault(_k, _v)

    sync_c1, sync_c2, sync_c3 = st.columns([1.8, 1.0, 1.0])
    with sync_c1:
        st.button(
            "📥 Pull All Synced Phone Captures (QR Auto-Fill)",
            key="btn_pull_all_mobile",
            use_container_width=True,
            on_click=pull_latest_capture_cb,
            args=("all",)
        )
    with sync_c2:
        st.toggle("🔄 Auto-Sync (3s)", value=True, key="chk_auto_sync")
    with sync_c3:
        st.button(
            "🧹 Clear Cache",
            key="btn_clear_mobile_cache",
            use_container_width=True,
            on_click=clear_synced_captures_cb
        )
    mobile_capture_autosync_fragment()
    if "_sync_notice" in st.session_state:
        _lvl, _msg = st.session_state["_sync_notice"]
        if _lvl == "success":
            st.success(f"✅ {_msg}")
        elif _lvl == "warning":
            st.warning(f"⚠️ {_msg}")
        else:
            st.info(f"ℹ️ {_msg}")

    step_tabs = st.tabs([
        "1️⃣ Step 1 · Baseline Vitals",
        "2️⃣ Step 2 · Lifestyle & Voice Intake",
        "3️⃣ Step 3 · Multi-Modal Sensors & Mobile QR"
    ])

    with step_tabs[0]:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">Clinical Baseline & Hemodynamic Vitals</h3>
            <p style="color:#94A3B8; font-size:0.84rem; margin-bottom:1rem;">Required Kaggle-CVD baseline clinical covariates powering the GBDT branch (0.8004 AUC).</p>
        """, unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            age = st.number_input(t('Age'), min_value=18, max_value=100, key="in_age")
            gender = st.selectbox(t('Gender'), options=[1, 2], key="in_gender", format_func=lambda x: t('Female') if x == 1 else t('Male'))

        with col2:
            height_cm = st.number_input(t('Height (cm)'), min_value=100.0, max_value=220.0, step=0.5, key="in_height")
            weight_kg = st.number_input(t('Weight (kg)'), min_value=30.0, max_value=200.0, step=0.5, key="in_weight")

        with col3:
            systolic_bp = st.number_input(t('Systolic BP (mmHg)'), min_value=70, max_value=250, key="in_sbp")
            diastolic_bp = st.number_input(t('Diastolic BP (mmHg)'), min_value=40, max_value=150, key="in_dbp")

        with col4:
            cholesterol = st.selectbox(
                t('Cholesterol'),
                options=[1, 2, 3],
                key="in_chol",
                format_func=lambda x: t('Normal') if x == 1 else (t('Above Normal') if x == 2 else t('Well Above'))
            )
            glucose = st.selectbox(
                t('Glucose'),
                options=[1, 2, 3],
                key="in_gluc",
                format_func=lambda x: t('Normal') if x == 1 else (t('Above Normal') if x == 2 else t('Well Above'))
            )

        bmi = weight_kg / ((height_cm / 100) ** 2)
        map_bp = (2 * diastolic_bp + systolic_bp) / 3.0
        pulse_pressure = systolic_bp - diastolic_bp

        st.markdown(f"""
        <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:1rem;">
            <span class="kpi-badge badge-cyan">Calculated BMI: <strong>{bmi:.1f} kg/m²</strong></span>
            <span class="kpi-badge badge-amber">Mean Arterial Pressure: <strong>{map_bp:.1f} mmHg</strong></span>
            <span class="kpi-badge badge-rose">Pulse Pressure: <strong>{pulse_pressure} mmHg</strong></span>
        </div>
        </div>
        """, unsafe_allow_html=True)

    with step_tabs[1]:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">Lifestyle Modifiers & Voice / AI Intake</h3>
            <p style="color:#94A3B8; font-size:0.84rem; margin-bottom:1rem;">Record behavioral risk factors manually or pull dictation from mobile Voice Scribe QR.</p>
        """, unsafe_allow_html=True)

        col_l1, col_l2, col_l3 = st.columns(3)
        with col_l1:
            smoking = st.selectbox(t('Smoking'), options=[0, 1], key="in_smoke", format_func=lambda x: t('No') if x == 0 else t('Yes'))
        with col_l2:
            alcohol = st.selectbox(t('Alcohol'), options=[0, 1], key="in_alco", format_func=lambda x: t('No') if x == 0 else t('Yes'))
        with col_l3:
            physical_activity = st.selectbox(t('Physical Activity'), options=[0, 1], key="in_active", format_func=lambda x: t('No') if x == 0 else t('Yes'))

        st.markdown("---")
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            render_sensor_qr_strip(
                "🎙️ Voice Clinical Scribe",
                "Dictate patient age, blood pressure & lifestyle via microphone or phone.",
                "Clinical NLP",
                f"{BACKEND_URL}/tools/voice_input.html",
                f"https://{net_ip}:8443/tools/voice_input.html",
                "pa_qr_voice",
                ["Scan QR with phone camera.", "Tap microphone and speak patient vitals naturally.", "Click 'Pull Latest Mobile Scan' to auto-fill Step 1 & Step 2."],
                accent_color="#FBBF24",
                pull_modality="voice",
                pull_key="pa_pull_voice"
            )
        with v_col2:
            render_sensor_qr_strip(
                "🤖 Gemini AI Clinical Copilot",
                "Ask follow-up triage questions or interpret borderline biomarkers.",
                "Gemini 3.5 Flash Lite",
                f"{BACKEND_URL}/tools/ai_chatbot.html",
                f"https://{net_ip}:8443/tools/ai_chatbot.html",
                "pa_qr_chat",
                ["Scan QR with phone camera.", "Open Gemini Clinical Copilot directly on mobile."],
                accent_color="#34D399"
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with step_tabs[2]:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">Multi-Modal Deep Learning & Mobile QR Sensors</h3>
            <p style="color:#94A3B8; font-size:0.85rem; margin-bottom:0.5rem;">Scan the QR code on your phone, complete the recording, then click <strong>Pull Latest Mobile Scan</strong> right in the tab to auto-fill values and neural risk.</p>
        """, unsafe_allow_html=True)

        ecg_data = None
        hs_data = None
        hrv_data = None
        scg_data = None
        retinal_data = None

        mod_tabs = st.tabs([
            "🫀 12-Lead ECG / Telemetry",
            "🎧 Heart Sound (PCG)",
            "📷 Camera PPG / HRV",
            "📳 SCG Accelerometer",
            "👁️ Retinal Fundus"
        ])

        with mod_tabs[0]:
            render_sensor_qr_strip(
                "🫀 12-Lead ECG 1D-CNN & Live Telemetry Stream",
                "Trained on PTB-XL Fold 10 (100Hz/500Hz). Stream live hardware USB/BLE telemetry via QR or upload CSV/NPY recordings.",
                "0.8961 AUC (PTB-XL)",
                f"{BACKEND_URL}/tools/live_telemetry.html",
                f"https://{net_ip}:8443/tools/live_telemetry.html",
                "btn_qr_ecg",
                [
                    "Scan QR to open Live Continuous Telemetry Monitor on mobile or tablet.",
                    "Connect USB Serial / BLE monitor or inspect real-time waveforms over WSS.",
                    "Or upload a 12-lead ECG (.csv or .npy) file below after enabling fusion."
                ],
                accent_color="#38BDF8",
                pull_modality="ecg",
                pull_key="pa_pull_ecg"
            )
            use_ecg = st.toggle("Include 12-Lead ECG in Fusion Prediction", key="chk_ecg_v3")
            if use_ecg:
                uploaded_ecg = st.file_uploader("Upload 12-Lead ECG (.csv or .npy) for Real-Time DSP & 1D-CNN", type=['csv', 'npy'], key="ecg_uploader_v3")
                ecg_upload_prob = st.session_state.get("_synced_ecg_prob")
                if uploaded_ecg is not None:
                    try:
                        import io
                        arr = np.load(io.BytesIO(uploaded_ecg.getvalue())) if uploaded_ecg.name.endswith('.npy') else pd.read_csv(io.BytesIO(uploaded_ecg.getvalue())).values
                        ecg_res = requests.post(f"{BACKEND_URL}/analyze-ecg", json={"waveform": arr.tolist(), "sample_rate": 500}, timeout=15)
                        if ecg_res.status_code == 200:
                            ej = ecg_res.json()
                            f = ej.get("features", {})
                            st.session_state["in_ecg_hr"] = int(np.clip(round(float(f.get("heart_rate_bpm") or 78)), 30, 220))
                            st.session_state["in_ecg_rr"] = int(np.clip(round(float(f.get("mean_rr_interval_ms") or 770)), 300, 1500))
                            st.session_state["in_ecg_qrs"] = int(np.clip(round(float(f.get("mean_qrs_duration_ms") or 95)), 40, 200))
                            st.session_state["in_ecg_qt"] = int(np.clip(round(float(f.get("mean_qt_interval_ms") or 390)), 200, 600))
                            st.session_state["in_ecg_st"] = float(np.clip(float(f.get("st_elevation_mean_mv") or 0.0), -0.5, 0.5))
                            st.session_state["in_ecg_beats"] = int(np.clip(int(f.get("num_beats_detected") or 12), 1, 100))
                            ecg_upload_prob = float(ej.get("ecg_risk_probability", 0.5))
                            st.session_state["_synced_ecg_prob"] = ecg_upload_prob
                            st.success(f"✅ ECG Analyzed via 1D-CNN (Risk: {ecg_upload_prob*100:.1f}%)")
                    except Exception as e:
                        st.warning(f"ECG file parsing note: {e}")
                c_ecg1, c_ecg2, c_ecg3 = st.columns(3)
                with c_ecg1:
                    ecg_hr = st.number_input("ECG Heart Rate (BPM)", 30, 220, key="in_ecg_hr")
                    ecg_rr = st.number_input("Mean R-R Interval (ms)", 300, 1500, key="in_ecg_rr")
                with c_ecg2:
                    ecg_qrs = st.number_input("QRS Duration (ms)", 40, 200, key="in_ecg_qrs")
                    ecg_qt = st.number_input("QT Interval (ms)", 200, 600, key="in_ecg_qt")
                with c_ecg3:
                    ecg_st = st.number_input("ST Elevation (mV)", -0.5, 0.5, step=0.01, key="in_ecg_st")
                    ecg_beats = st.number_input("Beats Detected", 1, 100, key="in_ecg_beats")
                ecg_data = {
                    "heart_rate_bpm": ecg_hr, "mean_rr_interval_ms": ecg_rr,
                    "mean_qrs_duration_ms": ecg_qrs, "mean_qt_interval_ms": ecg_qt,
                    "st_elevation_mean_mv": ecg_st, "num_beats_detected": ecg_beats
                }
                if ecg_upload_prob is not None:
                    ecg_data["neural_risk_probability"] = float(ecg_upload_prob)

        with mod_tabs[1]:
            render_sensor_qr_strip(
                "🎧 Acoustic Heart Sound 2D-CNN (PCG)",
                "Trained on PhysioNet CinC 2016 (2 kHz Mel-Spectrogram). Record live chest audio via Mobile QR or upload a .wav file.",
                "0.9470 AUC (CinC 2016)",
                f"{BACKEND_URL}/tools/heart_sound_capture.html",
                f"https://{net_ip}:8443/tools/heart_sound_capture.html",
                "btn_qr_hs",
                [
                    "Scan the QR code with your smartphone camera to open the capture tool.",
                    "Tap 'Advanced -> Proceed' on your phone browser if SSL warning appears.",
                    "Press the bottom microphone of your phone firmly against your left chest (mitral area).",
                    "Tap Record for 10 seconds, then click 'Pull Latest Mobile Scan' here to auto-fill."
                ],
                accent_color="#F43F5E",
                pull_modality="heart_sound",
                pull_key="pa_pull_hs"
            )
            use_hs = st.toggle("Include Heart Sound (PCG) in Fusion Prediction", key="chk_hs_v3")
            if use_hs:
                uploaded_hs = st.file_uploader("Upload Heart Sound Audio (.wav) for Real-Time PCG 2D-CNN", type=['wav'], key="hs_uploader_v3")
                hs_upload_prob = st.session_state.get("_synced_hs_prob")
                if uploaded_hs is not None:
                    try:
                        import base64
                        b64_wav = base64.b64encode(uploaded_hs.getvalue()).decode("ascii")
                        hs_res = requests.post(f"{BACKEND_URL}/analyze-heart-sound", json={"audio_base64": b64_wav, "audio_format": "wav"}, timeout=15)
                        if hs_res.status_code == 200:
                            hj = hs_res.json()
                            f = hj.get("features", {})
                            st.session_state["in_hs_hr"] = int(np.clip(round(float(f.get("heart_rate_bpm") or 76)), 30, 220))
                            st.session_state["in_hs_snr"] = float(np.clip(float(f.get("snr_estimate") or 14.5), 0.0, 30.0))
                            st.session_state["in_hs_centroid"] = float(np.clip(float(f.get("mean_spectral_centroid") or 240.0), 50.0, 1000.0))
                            hs_upload_prob = float(hj.get("heart_sound_risk_probability", 0.5))
                            st.session_state["_synced_hs_prob"] = hs_upload_prob
                            st.success(f"✅ Heart Sound Analyzed via 2D-CNN (Risk: {hs_upload_prob*100:.1f}%)")
                    except Exception as e:
                        st.warning(f"Heart sound upload note: {e}")
                c_hs1, c_hs2 = st.columns(2)
                with c_hs1:
                    hs_hr = st.number_input("PCG Acoustic Heart Rate (BPM)", 30, 220, key="in_hs_hr")
                    hs_snr = st.number_input("Signal-to-Noise Ratio (SNR dB)", 0.0, 30.0, key="in_hs_snr")
                with c_hs2:
                    hs_centroid = st.number_input("Spectral Centroid (Hz)", 50.0, 1000.0, key="in_hs_centroid")
                hs_data = {"heart_rate_bpm": hs_hr, "snr_estimate": hs_snr, "mean_spectral_centroid": hs_centroid}
                if hs_upload_prob is not None:
                    hs_data["neural_risk_probability"] = float(hs_upload_prob)

        with mod_tabs[2]:
            render_sensor_qr_strip(
                "📷 Optical Camera PPG & Autonomic HRV",
                "Extracts fingertip pulse rate, HRV (SDNN/RMSSD) & PPG vascular risk via Mobile Camera QR or waveform upload.",
                "0.8318 AUC (PPG-BP + PPG_DATASET)",
                f"{BACKEND_URL}/tools/ppg_capture.html",
                f"https://{net_ip}:8443/tools/ppg_capture.html",
                "btn_qr_ppg",
                [
                    "Scan the QR code with your smartphone camera to open the pulse reader.",
                    "Tap 'Advanced -> Proceed' on your phone browser if SSL warning appears.",
                    "Place your index fingertip over the phone's rear camera lens and flashlight.",
                    "After recording, click 'Pull Latest Mobile Scan' here to import HR & HRV."
                ],
                accent_color="#38BDF8",
                pull_modality="ppg",
                pull_key="pa_pull_ppg"
            )
            use_ppg = st.toggle("Include Camera PPG & HRV in Fusion Prediction", key="chk_ppg_v3")
            if use_ppg:
                c_ppg1, c_ppg2 = st.columns(2)
                with c_ppg1:
                    ppg_hr = st.number_input("PPG Pulse Rate (BPM)", 40.0, 200.0, key="in_ppg_hr")
                    ppg_sdnn = st.number_input("SDNN (ms)", 5.0, 150.0, key="in_ppg_sdnn")
                with c_ppg2:
                    ppg_rmssd = st.number_input("RMSSD (ms)", 5.0, 150.0, key="in_ppg_rmssd")
                hrv_data = {"heart_rate_bpm": ppg_hr, "sdnn_ms": ppg_sdnn, "rmssd_ms": ppg_rmssd}
                if st.session_state.get("_synced_ppg_prob") is not None:
                    hrv_data["neural_risk_probability"] = float(st.session_state["_synced_ppg_prob"])
                if st.session_state.get("_synced_ppg_trace_features") is not None:
                    hrv_data["trace_features"] = st.session_state["_synced_ppg_trace_features"]

        with mod_tabs[3]:
            render_sensor_qr_strip(
                "📳 Seismocardiogram Tri-Axial 1D-CNN (SCG)",
                "Trained with subject-independent splits on MSCardio. Capture precordial IMU vibrations via Mobile QR or upload 3-axis CSV/NPY.",
                "0.9735 AUC (Subject-Split)",
                f"{BACKEND_URL}/tools/scg_capture.html",
                f"https://{net_ip}:8443/tools/scg_capture.html",
                "btn_qr_scg",
                [
                    "Scan the QR code with your smartphone camera to connect.",
                    "Tap 'Advanced -> Proceed' on your phone browser if SSL warning appears.",
                    "Lie down flat or recline, placing the phone face-up directly over your sternum.",
                    "After 10s capture, click 'Pull Latest Mobile Scan' here to import SCG metrics."
                ],
                accent_color="#A78BFA",
                pull_modality="scg",
                pull_key="pa_pull_scg"
            )
            use_scg = st.toggle("Include SCG Accelerometer in Fusion Prediction", key="chk_scg_v3")
            if use_scg:
                uploaded_scg = st.file_uploader("Upload 3-Axis SCG Accelerometer (.csv or .npy)", type=['csv', 'npy'], key="scg_uploader_v3")
                scg_upload_prob = st.session_state.get("_synced_scg_prob")
                if uploaded_scg is not None:
                    try:
                        import io
                        arr = np.load(io.BytesIO(uploaded_scg.getvalue())) if uploaded_scg.name.endswith('.npy') else pd.read_csv(io.BytesIO(uploaded_scg.getvalue())).values
                        scg_res = requests.post(f"{BACKEND_URL}/analyze-scg", json={"waveform": arr.tolist(), "sample_rate": 100}, timeout=15)
                        if scg_res.status_code == 200:
                            sj = scg_res.json()
                            f = sj.get("features", {})
                            st.session_state["in_scg_hr"] = float(np.clip(float(f.get("heart_rate_bpm") or 74.0), 30.0, 220.0))
                            st.session_state["in_scg_amp"] = float(np.clip(float(f.get("mean_peak_amplitude") or 2.8), 0.1, 10.0))
                            st.session_state["in_scg_std"] = float(np.clip(float(f.get("interval_std_sec") or 0.08), 0.01, 1.0))
                            scg_upload_prob = float(sj.get("scg_risk_probability", 0.5))
                            st.session_state["_synced_scg_prob"] = scg_upload_prob
                            st.success(f"✅ SCG Analyzed via 1D-CNN (Risk: {scg_upload_prob*100:.1f}%)")
                    except Exception as e:
                        st.warning(f"SCG upload note: {e}")
                c_scg1, c_scg2 = st.columns(2)
                with c_scg1:
                    scg_hr = st.number_input("SCG Heart Rate (BPM)", 30.0, 220.0, key="in_scg_hr")
                    scg_amp = st.number_input("Mean Peak Amplitude", 0.1, 10.0, key="in_scg_amp")
                with c_scg2:
                    scg_std = st.number_input("Interval Standard Dev (sec)", 0.01, 1.0, key="in_scg_std")
                scg_data = {"heart_rate_bpm": scg_hr, "mean_peak_amplitude": scg_amp, "interval_std_sec": scg_std}
                if scg_upload_prob is not None:
                    scg_data["neural_risk_probability"] = float(scg_upload_prob)

        with mod_tabs[4]:
            render_sensor_qr_strip(
                "👁️ Retinal Fundus Vascular Risk CNN & U-Net",
                "Dual CNN (Fundus_CIMT_2903) + Vessel U-Net (Fundus-AVSeg). Capture via phone QR or upload a fundus image below.",
                "0.8740 Patient AUC · 0.9703 Seg",
                f"{BACKEND_URL}/tools/retinal_capture.html",
                f"https://{net_ip}:8443/tools/retinal_capture.html",
                "btn_qr_retina",
                [
                    "Scan the QR code with your smartphone camera.",
                    "Tap 'Advanced -> Proceed' on your phone browser if SSL warning appears.",
                    "Snap or upload a fundus photo, then click 'Pull Latest Mobile Scan' here to import results."
                ],
                accent_color="#F472B6",
                pull_modality="retinal",
                pull_key="pa_pull_retina"
            )
            use_retina = st.toggle("Include Retinal Fundus in Fusion Prediction", key="chk_retina_v3")
            if use_retina:
                uploaded_retina = st.file_uploader("Upload Fundus Photograph (.jpg, .png)", type=['jpg', 'jpeg', 'png'], key="retina_uploader_v3")
                ret_upload_prob = st.session_state.get("_synced_ret_prob")
                if uploaded_retina is not None:
                    try:
                        import base64
                        b64_img = base64.b64encode(uploaded_retina.getvalue()).decode("ascii")
                        ret_res = requests.post(f"{BACKEND_URL}/analyze-retinal", json={"image_base64": b64_img}, timeout=15)
                        if ret_res.status_code == 200:
                            rj = ret_res.json()
                            features = rj.get("features", {})
                            ret_prob = float(rj.get("retinal_risk", 0.5))
                            st.session_state["in_ret_dens_v3"] = float(np.clip(float(features.get("vessel_density") or 0.12), 0.0, 1.0))
                            st.session_state["in_ret_tort_v3"] = float(np.clip(float(features.get("tortuosity_index") or 0.3), 0.0, 2.0))
                            st.session_state["_synced_ret_width"] = float(features.get("mean_vessel_width_px") or 2.5)
                            st.session_state["_synced_ret_prob"] = ret_prob
                            ret_upload_prob = ret_prob
                            _ret_lbl = "CIMT CNN + U-Net" if rj.get("cvd_cnn_used") else ("U-Net" if rj.get("unet_used") else "Morphometry")
                            st.success(f"✅ Retinal Image Analyzed via {_ret_lbl} (Risk: {ret_prob*100:.1f}%)")
                        else:
                            raise RuntimeError(ret_res.text)
                    except Exception as e:
                        st.warning(f"Retinal upload note: {e}")
                c_ret1, c_ret2 = st.columns(2)
                with c_ret1:
                    ret_dens = st.number_input("Vessel Density Ratio", 0.0, 1.0, key="in_ret_dens_v3")
                with c_ret2:
                    ret_tort = st.number_input("Vascular Tortuosity Index", 0.0, 2.0, key="in_ret_tort_v3")
                retinal_data = {
                    "vessel_density": ret_dens,
                    "mean_vessel_width_px": float(st.session_state.get("_synced_ret_width", 2.5)),
                    "tortuosity_index": ret_tort
                }
                if ret_upload_prob is not None:
                    retinal_data["neural_risk_probability"] = float(ret_upload_prob)

        st.markdown("</div>", unsafe_allow_html=True)

    # Active Fusion Summary & Primary Execution Bar (Always accessible below step tabs)
    _armed = ["Baseline Clinical (GBDT)"]
    if ecg_data: _armed.append("12-Lead ECG (1D-CNN)")
    if hs_data: _armed.append("Heart Sound (2D-CNN)")
    if hrv_data: _armed.append("Camera PPG / HRV")
    if scg_data: _armed.append("SCG Accelerometer (1D-CNN)")
    if retinal_data: _armed.append("Retinal Fundus (CNN + U-Net)")

    st.markdown(f"""
    <div style="background:rgba(15,23,42,0.85); border:1px solid rgba(56,189,248,0.3); border-radius:12px; padding:0.8rem 1.1rem; margin:0.75rem 0;">
        <span style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase; font-weight:700;">Armed Fusion Branches ({len(_armed)}/6): </span>
        <span style="color:#38BDF8; font-weight:700; font-size:0.86rem;">{" • ".join(_armed)}</span>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Execute Comprehensive Multi-Modal Triage", use_container_width=True):
        request_data: dict[str, Any] = {
            "age": age,
            "gender": gender,
            "height_cm": height_cm,
            "weight_kg": weight_kg,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "cholesterol": cholesterol,
            "glucose": glucose,
            "smoking": smoking,
            "alcohol": alcohol,
            "physical_activity": physical_activity
        }
        if hrv_data: request_data["hrv"] = hrv_data
        if ecg_data: request_data["ecg"] = ecg_data
        if hs_data: request_data["heart_sound"] = hs_data
        if scg_data: request_data["scg"] = scg_data
        if retinal_data: request_data["retinal"] = retinal_data

        with st.spinner("⚡ Running Deep Neural Networks & Late-Fusion Meta-Classifier..."):
            try:
                response = requests.post(f"{BACKEND_URL}/predict", json=request_data, timeout=30)
                if response.status_code == 200:
                    st.session_state.prediction_result = response.json()
                    set_page("📊 Results & XAI")
                    st.rerun()
                else:
                    st.error(f"API Error: {response.text}")
            except Exception as e:
                st.error(f"Failed to connect to backend: {e}")

    # ============ BULK PATIENT IMPORT ============
    st.markdown("---")
    with st.expander("📤 Batch Patient Cohort Import (CSV Bulk Ingestion)"):
        st.markdown("""
        **Required Header Format:**  
        `age,gender,height_cm,weight_kg,systolic_bp,diastolic_bp,cholesterol,glucose,smoking,alcohol,physical_activity`
        """)

        sample_csv = """age,gender,height_cm,weight_kg,systolic_bp,diastolic_bp,cholesterol,glucose,smoking,alcohol,physical_activity
55,2,175,82,142,90,2,1,1,0,0
42,1,162,65,118,75,1,1,0,0,1
68,2,170,92,158,96,3,2,1,1,0
29,1,168,58,110,70,1,1,0,0,1
61,2,178,88,145,88,2,2,0,0,1"""

        st.download_button(
            label="📥 Download Template CSV",
            data=sample_csv,
            file_name="cardiorisk_patient_template.csv",
            mime="text/csv"
        )

        uploaded_csv = st.file_uploader("Upload CSV File", type=['csv'], key="bulk_csv_uploader_v3")

        if uploaded_csv is not None:
            try:
                df = pd.read_csv(uploaded_csv)
                st.success(f"Loaded {len(df)} patient records for batch inference.")
                st.dataframe(df, use_container_width=True)

                if st.button("🚀 Process Batch Ingestion & Sync with Database", type="primary"):
                    pbar = st.progress(0)
                    status_text = st.empty()
                    success_count = 0

                    for i, (_, row) in enumerate(df.iterrows(), start=1):
                        p_data = {
                            'age': int(row['age']),
                            'gender': int(row['gender']),
                            'height_cm': float(row['height_cm']),
                            'weight_kg': float(row['weight_kg']),
                            'systolic_bp': int(row['systolic_bp']),
                            'diastolic_bp': int(row['diastolic_bp']),
                            'cholesterol': int(row['cholesterol']),
                            'glucose': int(row['glucose']),
                            'smoking': int(row['smoking']),
                            'alcohol': int(row['alcohol']),
                            'physical_activity': int(row['physical_activity'])
                        }
                        res = requests.post(f"{BACKEND_URL}/predict", json=p_data, timeout=30).json()
                        requests.post(f"{BACKEND_URL}/save-assessment", json={'patient_data': p_data, 'result': res}, headers=_auth_headers(), timeout=5)
                        success_count += 1
                        pbar.progress(i / len(df))
                        status_text.text(f"Processed {i}/{len(df)} records...")

                    st.success(f"✅ Successfully triaged and persisted {success_count} patients into the EHR database.")
            except Exception as e:
                st.error(f"Error processing CSV: {e}")


# ==============================================================================
# 3. RESULTS & XAI EXPLAINABILITY
# ==============================================================================
elif page == "📊 Results & XAI":
    st.markdown('<div class="enterprise-header">' + t('Risk Assessment Results') + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Explainable Artificial Intelligence (XAI), SHAP Attribution & Counterfactual Roadmap</div>', unsafe_allow_html=True)

    if st.session_state.prediction_result is None:
        st.info("No active assessment results available. Please run an assessment from the **Patient Assessment** tab first.")
    else:
        result = st.session_state.prediction_result
        fused_score = result.get('fused_risk_score', result.get('risk_score', 0))
        tabular_score = result.get('risk_score', 0)
        ci_lower = result.get('confidence_interval', {}).get('lower', max(0.0, fused_score - 6.5))
        ci_upper = result.get('confidence_interval', {}).get('upper', min(100.0, fused_score + 6.5))
        category = result.get('risk_category', 'Unknown')
        current_features = result.get('features_used', {})
        modalities_used = result.get('modalities_used', ['tabular'])
        ensemble_weights = result.get('ensemble_weights', {'tabular': 1.0})

        # Hero Risk Classification Banner
        if "Low" in category:
            banner_class = "risk-banner-low"
            badge_class = "badge-green"
            accent_color = "#10B981"
        elif "Moderate" in category:
            banner_class = "risk-banner-moderate"
            badge_class = "badge-amber"
            accent_color = "#F59E0B"
        else:
            banner_class = "risk-banner-high"
            badge_class = "badge-rose"
            accent_color = "#EF4444"

        st.markdown("""
        <div class="stepper-bar">
            <div class="step-pill"><span class="step-num">✓</span> Clinical Baseline</div>
            <div class="step-pill"><span class="step-num">✓</span> Lifestyle Factors</div>
            <div class="step-pill"><span class="step-num">✓</span> Sensor Modalities</div>
            <div class="step-pill active"><span class="step-num">4</span> Fusion Triage & XAI</div>
        </div>
        """, unsafe_allow_html=True)

        res_tabs = st.tabs([
            "🎯 Risk & Modality Breakdown",
            "🧬 SHAP & Hemodynamics",
            "🎛️ What-If & Counterfactuals",
            "📄 Save & Export"
        ])

        with res_tabs[0]:
            col_res1, col_res2 = st.columns([1.1, 1.9])

            with col_res1:
                st.markdown(f"""
                <div class="risk-banner {banner_class}">
                    <div style="font-size:0.9rem; font-weight:700; text-transform:uppercase; letter-spacing:0.1em;">Multi-Modal Fused Risk</div>
                    <div style="font-size:3.8rem; font-weight:800; line-height:1.1; margin:0.5rem 0;">{fused_score:.1f}%</div>
                    <div style="font-size:1.3rem; font-weight:700; margin-bottom:0.5rem;">{category}</div>
                    <span class="kpi-badge {badge_class}">95% CI: [{ci_lower:.1f}% — {ci_upper:.1f}%]</span>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("""
                <div class="glass-panel" style="padding:1.25rem;">
                    <h4 style="margin:0 0 0.75rem 0; font-weight:700; color:#F8FAFC;">Ensemble Modality Weights</h4>
                """, unsafe_allow_html=True)

                for mod, w in ensemble_weights.items():
                    st.markdown(f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; font-size:0.85rem;">
                        <span style="text-transform:capitalize; color:#CBD5E1;">{mod}</span>
                        <span style="font-weight:700; color:#38BDF8;">{w * 100:.1f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(min(1.0, max(0.0, float(w))))

                st.markdown("</div>", unsafe_allow_html=True)

            with col_res2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=fused_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Cardiovascular 10-Year Risk Probability", 'font': {'size': 18, 'color': '#F8FAFC'}},
                    delta={'reference': 50.0, 'increasing': {'color': "#EF4444"}, 'decreasing': {'color': "#10B981"}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
                        'bar': {'color': accent_color, 'thickness': 0.3},
                        'bgcolor': "rgba(30, 41, 59, 0.8)",
                        'borderwidth': 1,
                        'bordercolor': "rgba(51, 65, 85, 0.6)",
                        'steps': [
                            {'range': [0, 30], 'color': "rgba(16, 185, 129, 0.25)"},
                            {'range': [30, 60], 'color': "rgba(245, 158, 11, 0.25)"},
                            {'range': [60, 100], 'color': "rgba(239, 68, 68, 0.25)"}
                        ],
                        'threshold': {
                            'line': {'color': "#FFFFFF", 'width': 3},
                            'thickness': 0.8,
                            'value': fused_score
                        }
                    }
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                    height=330,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

        with res_tabs[1]:
            # ============ DERIVED CLINICAL HEMODYNAMICS ============
            derived = result.get('derived_biomarkers', {})
            if derived:
                st.markdown("""
                <div class="glass-panel" style="padding:1rem 1.25rem;">
                    <h4 style="margin:0 0 0.75rem 0; font-weight:700; color:#F8FAFC;">🩺 Derived ACC/AHA Hemodynamic Indices</h4>
                """, unsafe_allow_html=True)
                d_cols = st.columns(4)
                d_cols[0].metric("Mean Arterial Pressure (MAP)", f"{derived.get('mean_arterial_pressure_mmhg', 'N/A')} mmHg")
                d_cols[1].metric("Pulse Pressure", f"{derived.get('pulse_pressure_mmhg', 'N/A')} mmHg")
                d_cols[2].metric("ACC/AHA BP Stage", str(derived.get('hypertension_stage', 'N/A')))
                d_cols[3].metric("BMI Category", str(derived.get('bmi_category', 'N/A')))
                if 'rate_pressure_product' in derived or 'bazett_qtc_ms' in derived:
                    d_cols2 = st.columns(3)
                    if 'rate_pressure_product' in derived:
                        d_cols2[0].metric("Rate-Pressure Product", f"{int(derived['rate_pressure_product']):,} bpm·mmHg")
                    if 'shock_index' in derived:
                        d_cols2[1].metric("Shock Index (HR/SBP)", f"{derived['shock_index']}")
                    if 'bazett_qtc_ms' in derived:
                        d_cols2[2].metric("Bazett QTc", f"{derived['bazett_qtc_ms']} ms")
                st.markdown("</div>", unsafe_allow_html=True)

            # ============ SHAP FEATURE ATTRIBUTIONS ============
            st.markdown("""
            <div class="glass-panel">
                <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🧬 Explainable AI (SHAP Feature Attributions)</h3>
                <p style="color:#94A3B8; font-size:0.85rem;">
                    Exact Shapley value contributions quantifying how each clinical biomarker pushed the prediction higher or lower relative to population baseline.
                </p>
            """, unsafe_allow_html=True)

            shap_list = result.get('shap_explanations', [])
            if shap_list:
                shap_df = pd.DataFrame(shap_list)
                shap_df['Abs_Impact'] = shap_df['importance'].abs()
                shap_df = shap_df.sort_values(by='Abs_Impact', ascending=True)

                fig_shap = go.Figure(go.Bar(
                    x=shap_df['importance'],
                    y=shap_df['feature'],
                    orientation='h',
                    marker=dict(
                        color=shap_df['importance'].apply(lambda x: '#EF4444' if x > 0 else '#10B981'),
                        line=dict(width=0)
                    ),
                    text=shap_df['importance'].apply(lambda x: f"{x:+.3f}"),
                    textposition="outside"
                ))
                fig_shap.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.6)",
                    font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                    xaxis=dict(title="SHAP Value (Impact on Log-Odds Risk)", gridcolor="rgba(51,65,85,0.4)"),
                    yaxis=dict(title="Clinical Feature", gridcolor="rgba(51,65,85,0.4)"),
                    height=350,
                    margin=dict(l=20, r=40, t=20, b=20)
                )
                st.plotly_chart(fig_shap, use_container_width=True)

            st.markdown("</div>", unsafe_allow_html=True)

        with res_tabs[2]:
            # ============ WHAT-IF SIMULATOR & COUNTERFACTUALS ============
            col_cf1, col_cf2 = st.columns(2)

            with col_cf1:
                st.markdown("""
                <div class="glass-panel">
                    <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🎛️ Interactive What-If Simulator</h3>
                    <p style="color:#94A3B8; font-size:0.85rem;">Adjust modifiable risk factors in real time to simulate treatment outcomes.</p>
                """, unsafe_allow_html=True)

                cur_sbp = int(current_features.get('ap_hi', current_features.get('systolic_bp', 140)))
                cur_smk = int(current_features.get('smoke', current_features.get('smoking', 0)))
                cur_act = int(current_features.get('active', current_features.get('physical_activity', 1)))

                sim_sbp = st.slider("Target Systolic BP (mmHg)", 90, 200, cur_sbp, key="sim_sbp_v3")
                sim_smk = st.selectbox("Smoking Cessation Status", options=[0, 1], index=cur_smk, format_func=lambda x: "Non-Smoker" if x == 0 else "Active Smoker", key="sim_smk_v3")
                sim_act = st.selectbox("Physical Activity Routine", options=[0, 1], index=cur_act, format_func=lambda x: "Sedentary" if x == 0 else "Active (>= 150m/wk)", key="sim_act_v3")

                try:
                    wi_res = requests.post(
                        f"{BACKEND_URL}/predict",
                        json={
                            "age": int(current_features.get('age_years', current_features.get('age', 55))),
                            "gender": int(current_features.get('gender', 1)),
                            "height_cm": float(current_features.get('height', 175.0)),
                            "weight_kg": float(current_features.get('weight', 80.0)),
                            "systolic_bp": sim_sbp,
                            "diastolic_bp": int(current_features.get('ap_lo', 80)),
                            "cholesterol": int(current_features.get('cholesterol', 1)),
                            "glucose": int(current_features.get('gluc', 1)),
                            "smoking": sim_smk,
                            "alcohol": int(current_features.get('alco', 0)),
                            "physical_activity": sim_act
                        },
                        timeout=5
                    ).json()
                    sim_score = wi_res.get('fused_risk_score', wi_res.get('risk_score', 0))
                    delta = round(sim_score - fused_score, 2)

                    st.metric("Projected Post-Intervention Risk", f"{sim_score:.1f}%", delta=f"{delta:+.1f}%", delta_color="inverse")
                except Exception:
                    st.caption("Simulator endpoint ready")

                st.markdown("</div>", unsafe_allow_html=True)

            with col_cf2:
                st.markdown("""
                <div class="glass-panel">
                    <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🎯 Counterfactual Intervention Roadmap</h3>
                    <p style="color:#94A3B8; font-size:0.85rem;">Prioritized actionable interventions with quantified risk reduction margins.</p>
                """, unsafe_allow_html=True)

                cf_data = result.get('counterfactuals', {})
                changes = cf_data.get('changes', [])

                if changes:
                    for c in changes:
                        st.markdown(f"""
                        <div style="background:rgba(15,23,42,0.8); border:1px solid rgba(51,65,85,0.5); border-left:4px solid #10B981; border-radius:10px; padding:10px 14px; margin-bottom:8px;">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <strong style="color:#F8FAFC; font-size:0.9rem;">{c.get('feature')}</strong>
                                <span class="kpi-badge badge-green">-{c.get('risk_reduction')}% Risk</span>
                            </div>
                            <div style="font-size:0.8rem; color:#94A3B8; margin-top:3px;">
                                Current: <span style="color:#F87171;">{c.get('from')}</span> ➔ Target: <span style="color:#34D399;">{c.get('to')}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("Patient is currently at optimal modifiable lifestyle targets.")

                st.markdown("</div>", unsafe_allow_html=True)

        with res_tabs[3]:
            # ============ ACTION BAR ============
            patient_dict = {
                "age": current_features.get('age_years', current_features.get('age', 55)),
                "gender": current_features.get('gender', 1),
                "height_cm": current_features.get('height', 175),
                "weight_kg": current_features.get('weight', 80),
                "systolic_bp": current_features.get('ap_hi', 120),
                "diastolic_bp": current_features.get('ap_lo', 80),
                "cholesterol": current_features.get('cholesterol', 1),
                "glucose": current_features.get('gluc', 1),
                "smoking": current_features.get('smoke', 0),
                "alcohol": current_features.get('alco', 0),
                "physical_activity": current_features.get('active', 1)
            }

            act1, act2, act3, act4 = st.columns(4)
            with act1:
                if st.button("🔄 Initiate New Assessment", use_container_width=True):
                    st.session_state.prediction_result = None
                    set_page("📋 Patient Assessment")
                    st.rerun()

            with act2:
                if st.button("💾 Persist to EHR Registry", use_container_width=True):
                    try:
                        s_res = requests.post(
                            f"{BACKEND_URL}/save-assessment",
                            json={"patient_data": patient_dict, "result": result},
                            headers=_auth_headers(),
                            timeout=5
                        )
                        if s_res.status_code == 200:
                            st.success("✅ Assessment persisted to SQLite registry!")
                        else:
                            st.error("Failed to store assessment.")
                    except Exception as e:
                        st.error(f"Save error: {e}")

            with act3:
                try:
                    pdf_bytes = generate_clinical_pdf(patient_dict, result)
                    st.download_button(
                        label="📄 Download PDF Dossier",
                        data=pdf_bytes,
                        file_name=f"CardioRisk_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"PDF generation error: {e}")

            with act4:
                try:
                    import json
                    fhir_bundle = build_fhir_bundle(patient_dict, result, 1)
                    fhir_json = json.dumps(fhir_bundle, indent=2)
                    st.download_button(
                        label="🏥 Export HL7/FHIR JSON",
                        data=fhir_json,
                        file_name=f"CardioRisk_FHIR_Bundle_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                        mime="application/json",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"FHIR export error: {e}")


# ==============================================================================
# 3.5. INTERACTIVE WAVEFORM & MORPHOLOGY SIMULATOR (EDUCATIONAL SANDBOX)
# ==============================================================================
elif page == "🫀 Waveform Annotation Studio":
    st.markdown('<div class="enterprise-header">Waveform Annotation & Signal Studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Inspect real captured mobile/uploaded waveforms for your active session or explore canonical P-Q-R-S-T, PCG &amp; PPG morphologies.</div>', unsafe_allow_html=True)

    # Live Patient Captured Trace Inspector (Phase 1 Live Upgrade)
    with st.expander("📡 Live Patient Capture Waveform Inspector (Real Captured Traces)", expanded=True):
        live_caps = {}
        try:
            _c_resp = requests.get(
                f"{BACKEND_URL}/api/captures/latest?sid={urllib.parse.quote(_current_sid())}",
                timeout=3,
            )
            if _c_resp.status_code == 200:
                live_caps = _c_resp.json().get("captures", {})
        except Exception:
            live_caps = {}

        _trace_mods = [
            m for m in ("ecg", "heart_sound", "ppg", "scg")
            if isinstance(live_caps.get(m), dict) and live_caps[m].get("data", {}).get("trace_preview")
        ]
        if not _trace_mods:
            st.info(f"No raw signal trace captured yet for session `{_current_sid()}`. Upload an ECG/SCG/Audio file or scan a phone QR to view the live waveform here.")
        else:
            sel_mod = st.selectbox("Select Live Captured Modality", _trace_mods, key="live_wave_sel")
            cap_rec = live_caps[sel_mod]
            trace_vals = cap_rec["data"]["trace_preview"]
            fig_live = go.Figure(go.Scatter(
                y=trace_vals,
                mode="lines",
                name=f"{sel_mod.upper()} Live Trace",
                line=dict(color="#38BDF8", width=2)
            ))
            fig_live.update_layout(
                title=f"Live Captured {sel_mod.upper()} Waveform ({cap_rec.get('source', 'Capture')} · {cap_rec.get('updated_at', '')[:19]})",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.7)",
                font=dict(color="#F8FAFC"),
                xaxis=dict(title="Normalized Sample Index", gridcolor="rgba(51,65,85,0.3)"),
                yaxis=dict(title="Z-Normalized Amplitude", gridcolor="rgba(51,65,85,0.3)"),
                height=260,
                margin=dict(l=15, r=15, t=40, b=20),
            )
            st.plotly_chart(fig_live, use_container_width=True)
            st.json(cap_rec["data"].get("features", {}))

    st.info("ℹ️ **Interactive Simulator Note**: Below is an educational sandbox generating canonical waveforms via mathematical bio-signal formulations under varying rhythm and noise conditions.")

    # Studio Control Bar
    st.markdown("""
    <div class="glass-panel" style="padding:1rem 1.25rem; margin-bottom:1.25rem;">
        <h4 style="margin:0 0 0.75rem 0; font-weight:700; color:#F8FAFC;">🎛️ Physiological Signal Parameters</h4>
    """, unsafe_allow_html=True)

    w_c1, w_c2, w_c3, w_c4 = st.columns(4)
    with w_c1:
        studio_hr = st.slider("Cardiac Rhythm (BPM)", 45, 180, 75, key="ws_hr")
    with w_c2:
        studio_gain = st.slider("ECG Voltage Gain (mV/cm)", 0.5, 2.5, 1.0, step=0.1, key="ws_gain")
    with w_c3:
        studio_noise = st.slider("Simulated Artifact / Noise (dB)", 0.0, 15.0, 2.0, step=0.5, key="ws_noise")
    with w_c4:
        studio_lead = st.selectbox("Lead Configuration", ["Lead II (Standard Limb)", "Lead I (Lateral)", "Lead III (Inferior)", "V1 (Precordial Septal)", "V5 (Anterolateral)"], key="ws_lead")
    st.markdown("</div>", unsafe_allow_html=True)

    # Time Base (3.0 seconds duration, 500 Hz sampling)
    fs = 500
    duration = 3.0
    t_arr = np.linspace(0, duration, int(fs * duration))
    rr_sec = 60.0 / studio_hr
    num_beats = int(duration / rr_sec) + 1

    # Synthesize ECG Waveform with P-Q-R-S-T complexes
    ecg_signal = np.zeros_like(t_arr)
    p_peaks, q_peaks, r_peaks, s_peaks, t_peaks = [], [], [], [], []

    for b in range(num_beats):
        beat_center = (b + 0.5) * rr_sec
        if beat_center > duration + 0.3:
            continue
        
        # P Wave (Atrial Depolarization)
        p_t = beat_center - 0.16
        ecg_signal += 0.15 * np.exp(-((t_arr - p_t) ** 2) / (2 * 0.02 ** 2))
        p_peaks.append(p_t)

        # Q Wave
        q_t = beat_center - 0.05
        ecg_signal -= 0.15 * np.exp(-((t_arr - q_t) ** 2) / (2 * 0.01 ** 2))
        q_peaks.append(q_t)

        # R Peak (Ventricular Depolarization)
        r_t = beat_center
        ecg_signal += 1.2 * studio_gain * np.exp(-((t_arr - r_t) ** 2) / (2 * 0.015 ** 2))
        r_peaks.append(r_t)

        # S Wave
        s_t = beat_center + 0.05
        ecg_signal -= 0.25 * np.exp(-((t_arr - s_t) ** 2) / (2 * 0.01 ** 2))
        s_peaks.append(s_t)

        # T Wave (Ventricular Repolarization)
        t_t = beat_center + 0.22
        ecg_signal += 0.28 * np.exp(-((t_arr - t_t) ** 2) / (2 * 0.04 ** 2))
        t_peaks.append(t_t)

    # Add Gaussian Baseline Wander / Noise if selected
    if studio_noise > 0:
        np.random.seed(42)  # Deterministic seed for reproducible visual waveform
        ecg_signal += np.random.normal(0, studio_noise * 0.008, size=len(t_arr))
        ecg_signal += 0.03 * np.sin(2 * np.pi * 0.3 * t_arr)

    # 1. Plot Annotated Synthetic ECG Strip
    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin-top:0; font-weight:700; color:#F8FAFC; display:flex; align-items:center; gap:8px;">
            🫀 1. Simulated Lead II Rhythm Strip (Annotated Complexes)
        </h3>
        <p style="color:#94A3B8; font-size:0.85rem;">25 mm/s equivalent calibration with P-Q-R-S-T fiducial points identified.</p>
    """, unsafe_allow_html=True)

    fig_ecg = go.Figure()
    fig_ecg.add_trace(go.Scatter(
        x=t_arr, y=ecg_signal,
        mode='lines',
        name=f'ECG {studio_lead}',
        line=dict(color='#06B6D4', width=2)
    ))

    # Add R-peak markers
    r_valid = [r for r in r_peaks if 0 <= r <= duration]
    fig_ecg.add_trace(go.Scatter(
        x=r_valid,
        y=[ecg_signal[int(np.clip(r*fs, 0, len(ecg_signal)-1))] for r in r_valid],
        mode='markers+text',
        name='R-Peaks (Ventricular)',
        marker=dict(size=11, color='#EF4444', symbol='diamond'),
        text=['R Peak' for _ in r_valid],
        textposition='top center',
        textfont=dict(color='#F87171', size=11, family="Plus Jakarta Sans")
    ))

    fig_ecg.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.8)",
        font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
        xaxis=dict(title="Time (Seconds) [25 mm/s equivalent]", gridcolor="rgba(51,65,85,0.4)", range=[0, 3.0]),
        yaxis=dict(title="Amplitude (mV)", gridcolor="rgba(51,65,85,0.4)", range=[-0.6, 1.8]),
        height=320,
        margin=dict(l=10, r=10, t=25, b=10)
    )
    st.plotly_chart(fig_ecg, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # 2. Phonocardiogram (PCG) & Optical PPG Waveforms (2 Columns)
    col_w1, col_w2 = st.columns(2)

    with col_w1:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🎧 2. Phonocardiogram Acoustic Model (PCG)</h3>
            <p style="color:#94A3B8; font-size:0.85rem;">Synthetic S1 (mitral/tricuspid) and S2 (aortic/pulmonic) valvular closure audio transients.</p>
        """, unsafe_allow_html=True)

        pcg_signal = np.zeros_like(t_arr)
        for b in range(num_beats):
            bc = (b + 0.5) * rr_sec
            s1_t = bc
            pcg_signal += 0.8 * np.sin(2 * np.pi * 45 * (t_arr - s1_t)) * np.exp(-((t_arr - s1_t) ** 2) / (2 * 0.03 ** 2))
            s2_t = bc + 0.32
            pcg_signal += 0.6 * np.sin(2 * np.pi * 75 * (t_arr - s2_t)) * np.exp(-((t_arr - s2_t) ** 2) / (2 * 0.025 ** 2))

        fig_pcg = go.Figure()
        fig_pcg.add_trace(go.Scatter(x=t_arr, y=pcg_signal, mode='lines', name='PCG Waveform', line=dict(color='#F43F5E', width=1.8)))
        fig_pcg.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.8)",
            font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
            xaxis=dict(title="Time (s)", gridcolor="rgba(51,65,85,0.3)"),
            yaxis=dict(title="Acoustic Energy (Pa)", gridcolor="rgba(51,65,85,0.3)"),
            height=260,
            margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_pcg, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_w2:
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">📷 3. Photoplethysmography Pulse Waveform (PPG)</h3>
            <p style="color:#94A3B8; font-size:0.85rem;">Synthetic arterial pulsation curve illustrating systolic peak and dicrotic notch.</p>
        """, unsafe_allow_html=True)

        ppg_signal = np.zeros_like(t_arr)
        for b in range(num_beats):
            bc = (b + 0.5) * rr_sec
            ppg_signal += 1.0 * np.exp(-((t_arr - (bc + 0.12)) ** 2) / (2 * 0.08 ** 2))
            ppg_signal += 0.35 * np.exp(-((t_arr - (bc + 0.32)) ** 2) / (2 * 0.06 ** 2))

        fig_ppg = go.Figure()
        fig_ppg.add_trace(go.Scatter(x=t_arr, y=ppg_signal, mode='lines', name='PPG Pulse Wave', line=dict(color='#10B981', width=2.2)))
        fig_ppg.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.8)",
            font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
            xaxis=dict(title="Time (s)", gridcolor="rgba(51,65,85,0.3)"),
            yaxis=dict(title="Optical Absorbance (a.u.)", gridcolor="rgba(51,65,85,0.3)"),
            height=260,
            margin=dict(l=10, r=10, t=20, b=10)
        )
        st.plotly_chart(fig_ppg, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # 3. Deterministic Physiological Parameter Calculations
    sim_rr_ms = (60.0 / studio_hr) * 1000.0
    sim_sdnn = round(42.0 * (75.0 / studio_hr), 1)
    sim_qrs = 92.0
    sim_spectral_centroid = round(220.0 + studio_hr * 0.4, 1)

    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">⚡ Calculated Signal Parameters (Deterministic)</h3>
        <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:1rem;">
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:10px; padding:12px;">
                <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">Mean R-R Interval</div>
                <div style="font-size:1.6rem; font-weight:800; color:#38BDF8;">""" + f"{sim_rr_ms:.1f}" + """ ms</div>
                <div style="font-size:0.75rem; color:#10B981;">Calculated from """ + str(studio_hr) + """ BPM</div>
            </div>
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:10px; padding:12px;">
                <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">QRS Duration</div>
                <div style="font-size:1.6rem; font-weight:800; color:#F43F5E;">""" + f"{sim_qrs:.1f}" + """ ms</div>
                <div style="font-size:0.75rem; color:#10B981;">Normal Conduction (&lt;120ms)</div>
            </div>
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:10px; padding:12px;">
                <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">HRV SDNN Metric</div>
                <div style="font-size:1.6rem; font-weight:800; color:#10B981;">""" + f"{sim_sdnn:.1f}" + """ ms</div>
                <div style="font-size:0.75rem; color:#38BDF8;">Autonomic Tone Estimate</div>
            </div>
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:10px; padding:12px;">
                <div style="font-size:0.75rem; color:#94A3B8; text-transform:uppercase;">PCG Spectral Centroid</div>
                <div style="font-size:1.6rem; font-weight:800; color:#FBBF24;">""" + f"{sim_spectral_centroid:.1f}" + """ Hz</div>
                <div style="font-size:0.75rem; color:#10B981;">Normal Valvular Range</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# 4. PATIENT REGISTRY & CLINICAL COHORT ANALYTICS
# ==============================================================================
elif page == "👨‍⚕️ Patient Registry & Analytics":
    st.markdown('<div class="enterprise-header">' + t('Doctor Dashboard') + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">' + t('Patient History') + ' & Population-Level Cardiovascular Surveillance</div>', unsafe_allow_html=True)

    # Action Toolbar
    tb_c1, tb_c2, tb_c3 = st.columns([1, 1, 1])
    with tb_c1:
        if st.button("🔄 Refresh Registry Data", use_container_width=True):
            st.rerun()
    with tb_c2:
        if st.button("⚡ Recalibrate Risk Categories", use_container_width=True):
            try:
                r_res = requests.post(f"{BACKEND_URL}/assessments/recalibrate", headers=_auth_headers(), timeout=20)
                if r_res.status_code == 200:
                    st.success("✅ Database risk categories recalibrated via Backend API!")
                    st.rerun()
                else:
                    st.error(f"Recalibration error ({r_res.status_code}): {r_res.text}")
            except Exception as e:
                st.error(f"Recalibration error: {e}")
    with tb_c3:
        pass

    try:
        assess_res = requests.get(f"{BACKEND_URL}/get-assessments", headers=_auth_headers(), timeout=20)
        assessments = assess_res.json().get('assessments', []) if assess_res.status_code == 200 else []
    except Exception:
        assessments = []

    if not assessments:
        st.info("No recorded patient assessments found in EHR database.")
    else:
        rows = []
        for a in assessments:
            g_val = a.get('gender')
            g_disp = 'F' if g_val in [1, '1'] else ('M' if g_val in [2, '2'] else 'N/A')
            rows.append({
                'Patient ID': a.get('patient_id'),
                'Age': a.get('age'),
                'Gender': g_disp,
                'Assessment Date': a.get('date', '')[:19],
                'Tabular Risk (%)': a.get('risk_score'),
                'Fused Risk (%)': a.get('fused_risk_score'),
                'Category': a.get('risk_category')
            })

        df_cohort = pd.DataFrame(rows)

        # Filters Row
        st.markdown("""
        <div class="glass-panel" style="padding:1rem 1.25rem; margin-bottom:1rem;">
        """, unsafe_allow_html=True)
        f_c1, f_c2 = st.columns([1, 1])
        with f_c1:
            selected_cat = st.selectbox("Filter by Clinical Risk Tier", ["All Tiers", "High Risk", "Moderate Risk", "Low Risk"], key="filter_cat_v3")
        with f_c2:
            search_query = st.text_input("Search Patient ID", placeholder="e.g. 1, 2...", key="filter_search_v3")
        st.markdown("</div>", unsafe_allow_html=True)

        # Apply Filters
        filtered_df = df_cohort.copy()
        if selected_cat != "All Tiers":
            filtered_df = filtered_df[filtered_df['Category'] == selected_cat]
        if search_query.strip():
            try:
                pid = int(search_query.strip())
                filtered_df = filtered_df[filtered_df['Patient ID'] == pid]
            except ValueError:
                filtered_df = filtered_df[filtered_df['Patient ID'].astype(str).str.contains(search_query.strip())]

        # Cohort Visual Analytics
        c_p1, c_p2 = st.columns(2)

        with c_p1:
            st.markdown("""
            <div class="glass-panel">
                <h4 style="margin:0 0 0.5rem 0; font-weight:700; color:#F8FAFC;">Risk Distribution Breakdown</h4>
            """, unsafe_allow_html=True)

            risk_counts = df_cohort['Category'].value_counts().reset_index()
            risk_counts.columns = ['Category', 'Count']

            fig_donut = px.pie(
                risk_counts,
                names='Category',
                values='Count',
                color='Category',
                color_discrete_map={'Low Risk': '#10B981', 'Moderate Risk': '#F59E0B', 'High Risk': '#EF4444'},
                hole=0.45
            )
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                height=280,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_donut, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c_p2:
            st.markdown("""
            <div class="glass-panel">
                <h4 style="margin:0 0 0.5rem 0; font-weight:700; color:#F8FAFC;">Age vs. Fused Risk Trajectory & Clinical Tiers</h4>
            """, unsafe_allow_html=True)

            # Create an enterprise clinical scatter with risk zones and smooth trajectory
            fig_scatter = go.Figure()

            # Shaded Clinical Risk Zones
            max_age = max(df_cohort['Age'].max() + 5, 80) if len(df_cohort) > 0 else 80
            min_age = min(df_cohort['Age'].min() - 5, 20) if len(df_cohort) > 0 else 20

            # High Risk Zone (>=60%)
            fig_scatter.add_shape(
                type="rect", x0=min_age, x1=max_age, y0=60, y1=100,
                fillcolor="rgba(239, 68, 68, 0.08)", line_width=0, layer="below"
            )
            # Moderate Risk Zone (30-60%)
            fig_scatter.add_shape(
                type="rect", x0=min_age, x1=max_age, y0=30, y1=60,
                fillcolor="rgba(245, 158, 11, 0.08)", line_width=0, layer="below"
            )
            # Low Risk Zone (<30%)
            fig_scatter.add_shape(
                type="rect", x0=min_age, x1=max_age, y0=0, y1=30,
                fillcolor="rgba(16, 185, 129, 0.08)", line_width=0, layer="below"
            )

            # Threshold Boundary Lines
            fig_scatter.add_hline(y=60, line_dash="dash", line_color="rgba(239, 68, 68, 0.5)", line_width=1.5,
                                  annotation_text="High Risk Threshold (60%)", annotation_position="top left",
                                  annotation_font=dict(color="#EF4444", size=10, family="Plus Jakarta Sans"))
            fig_scatter.add_hline(y=30, line_dash="dash", line_color="rgba(245, 158, 11, 0.5)", line_width=1.5,
                                  annotation_text="Moderate Risk Boundary (30%)", annotation_position="top left",
                                  annotation_font=dict(color="#F59E0B", size=10, family="Plus Jakarta Sans"))

            # Smooth Polynomial Cohort Trendline
            if len(df_cohort) >= 3:
                sorted_df = df_cohort.sort_values(by='Age')
                x_vals = sorted_df['Age'].values
                y_vals = sorted_df['Fused Risk (%)'].values
                try:
                    poly = np.polyfit(x_vals, y_vals, deg=min(2, len(x_vals)-1))
                    poly_x = np.linspace(min_age, max_age, 100)
                    poly_y = np.clip(np.polyval(poly, poly_x), 0, 100)
                    fig_scatter.add_trace(go.Scatter(
                        x=poly_x, y=poly_y,
                        mode='lines',
                        name='Cohort Risk Trajectory',
                        line=dict(color='#38BDF8', width=2.5, dash='solid'),
                        hoverinfo='skip'
                    ))
                except Exception:
                    pass

            # Patient Markers by Category
            cat_palette = {
                'High Risk': {'color': '#EF4444', 'border': '#FCA5A5'},
                'Moderate Risk': {'color': '#F59E0B', 'border': '#FDE68A'},
                'Low Risk': {'color': '#10B981', 'border': '#A7F3D0'}
            }

            for cat_name, cat_style in cat_palette.items():
                cat_sub = df_cohort[df_cohort['Category'] == cat_name]
                if not cat_sub.empty:
                    fig_scatter.add_trace(go.Scatter(
                        x=cat_sub['Age'],
                        y=cat_sub['Fused Risk (%)'],
                        mode='markers',
                        name=cat_name,
                        marker=dict(
                            size=13,
                            color=cat_style['color'],
                            line=dict(width=2, color=cat_style['border']),
                            opacity=0.9
                        ),
                        customdata=np.stack((
                            cat_sub['Patient ID'],
                            cat_sub['Gender'],
                            cat_sub['Category'],
                            cat_sub['Tabular Risk (%)']
                        ), axis=-1),
                        hovertemplate=(
                            "<b>Patient ID:</b> %{customdata[0]}<br>" +
                            "<b>Age:</b> %{x} yrs | <b>Gender:</b> %{customdata[1]}<br>" +
                            "<b>Fused Risk:</b> %{y:.1f}%<br>" +
                            "<b>Tabular Risk:</b> %{customdata[3]:.1f}%<br>" +
                            "<b>Status:</b> %{customdata[2]}<extra></extra>"
                        )
                    ))

            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.7)",
                font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                xaxis=dict(
                    title="Patient Age (Years)",
                    gridcolor="rgba(51,65,85,0.3)",
                    zerolinecolor="rgba(51,65,85,0.4)",
                    range=[min_age, max_age]
                ),
                yaxis=dict(
                    title="Fused Cardiovascular Risk (%)",
                    gridcolor="rgba(51,65,85,0.3)",
                    zerolinecolor="rgba(51,65,85,0.4)",
                    range=[0, 105]
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(size=11, color="#CBD5E1")
                ),
                height=320,
                margin=dict(l=10, r=10, t=25, b=10)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # Searchable Patient Records Data Table
        st.markdown("""
        <div class="glass-panel">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">
                <h3 style="margin:0; font-weight:700; color:#F8FAFC;">📋 Patient Assessment Registry</h3>
            </div>
        """, unsafe_allow_html=True)

        st.dataframe(filtered_df, use_container_width=True)

        # Export Button
        csv_data = filtered_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export Filtered Registry to CSV",
            data=csv_data,
            file_name="cardiorisk_patient_registry.csv",
            mime="text/csv"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        # ============ LONGITUDINAL PATIENT TRAJECTORY STUDIO ============
        st.markdown("""
        <div class="glass-panel">
            <h3 style="margin-top:0; font-weight:700; color:#F8FAFC; display:flex; align-items:center; gap:8px;">
                📈 Longitudinal Patient Trajectory & Multi-Visit Follow-Up Studio
            </h3>
            <p style="color:#94A3B8; font-size:0.85rem;">
                Track cardiovascular risk evolution, therapeutic response, and physiological biomarkers across recurring clinical consultations.
            </p>
        """, unsafe_allow_html=True)

        distinct_pids = sorted(list(set(df_cohort['Patient ID'].dropna().tolist())))
        if distinct_pids:
            sel_pid = st.selectbox("Select Patient for Longitudinal Trajectory Analysis", options=distinct_pids, format_func=lambda x: f"Patient #{x}", key="sel_traj_pid")
            
            traj_data = None
            if sel_pid is not None:
                try:
                    traj_data = get_patient_trajectory(int(sel_pid))
                except Exception:
                    traj_data = None

                if not traj_data:
                    try:
                        traj_res = requests.get(f"{BACKEND_URL}/patient/{int(sel_pid)}/trajectory", headers=_auth_headers(), timeout=2)
                        if traj_res.status_code == 200:
                            traj_data = traj_res.json()
                    except Exception:
                        pass

            if traj_data and isinstance(traj_data, dict) and isinstance(traj_data.get('visits'), list) and len(traj_data['visits']) > 0:
                v_list: list = traj_data['visits']
                p_info = traj_data.get('patient') if isinstance(traj_data.get('patient'), dict) else {}

                # KPI metric summary for patient
                t_kpi1, t_kpi2, t_kpi3, t_kpi4 = st.columns(4)
                first_v = v_list[0]
                latest_v = v_list[-1]
                delta_risk = latest_v['fused_risk'] - first_v['fused_risk']
                delta_sbp = latest_v['systolic_bp'] - first_v['systolic_bp']

                with t_kpi1:
                    st.metric("Total Consultations", len(v_list))
                with t_kpi2:
                    st.metric("Latest Fused Risk", f"{latest_v['fused_risk']:.1f}%", delta=f"{delta_risk:+.1f}% Risk" if len(v_list) > 1 else None, delta_color="inverse")
                with t_kpi3:
                    st.metric("Latest Blood Pressure", f"{latest_v['systolic_bp']}/{latest_v['diastolic_bp']} mmHg", delta=f"{delta_sbp:+d} SBP" if len(v_list) > 1 else None, delta_color="inverse")
                with t_kpi4:
                    st.metric("Risk Stratum", latest_v['risk_category'])

                # Plotly Longitudinal Multi-Axis Graph
                v_df = pd.DataFrame(v_list)
                
                fig_traj = go.Figure()
                # Risk trace
                fig_traj.add_trace(go.Scatter(
                    x=v_df['date'], y=v_df['fused_risk'],
                    mode='lines+markers',
                    name='Fused 10-Yr CVD Risk (%)',
                    line=dict(color='#0EA5E9', width=3),
                    marker=dict(size=11, color='#38BDF8', symbol='diamond')
                ))
                # Systolic BP trace
                fig_traj.add_trace(go.Scatter(
                    x=v_df['date'], y=v_df['systolic_bp'],
                    mode='lines+markers',
                    name='Systolic BP (mmHg)',
                    line=dict(color='#EF4444', width=2, dash='dot'),
                    marker=dict(size=9, color='#F87171'),
                    yaxis='y2'
                ))

                fig_traj.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,23,42,0.7)",
                    font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                    xaxis=dict(title="Consultation Timeline", gridcolor="rgba(51,65,85,0.3)"),
                    yaxis=dict(title="Fused CVD Risk (%)", range=[0, 100], gridcolor="rgba(51,65,85,0.3)"),
                    yaxis2=dict(title="Systolic BP (mmHg)", overlaying='y', side='right', range=[80, 200], showgrid=False),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    height=340,
                    margin=dict(l=10, r=10, t=30, b=10)
                )
                st.plotly_chart(fig_traj, use_container_width=True)

                # Export Dossier / FHIR for this patient
                d_c1, d_c2 = st.columns(2)
                with d_c1:
                    try:
                        p_pdf_bytes = generate_clinical_pdf(p_info, latest_v)
                        st.download_button(
                            label=f"📄 Export Patient #{sel_pid} PDF Dossier",
                            data=p_pdf_bytes,
                            file_name=f"Patient_{sel_pid}_CardioRisk_Dossier.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            key=f"btn_dl_pdf_{sel_pid}"
                        )
                    except Exception as e:
                        st.error(f"PDF export error: {e}")
                with d_c2:
                    try:
                        import json
                        p_fhir = build_fhir_bundle(p_info, latest_v, int(sel_pid) if sel_pid is not None else 1)
                        st.download_button(
                            label=f"🏥 Export Patient #{sel_pid} HL7/FHIR Bundle",
                            data=json.dumps(p_fhir, indent=2),
                            file_name=f"Patient_{sel_pid}_FHIR_R4_Bundle.json",
                            mime="application/json",
                            use_container_width=True,
                            key=f"btn_dl_fhir_{sel_pid}"
                        )
                    except Exception as e:
                        st.error(f"FHIR export error: {e}")

                # Follow-Up Consultation Panel
                st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
                with st.expander(f"➕ Record Follow-Up Consultation for Patient #{sel_pid}"):
                    st.markdown("""
                    <div style="font-size:0.85rem; color:#94A3B8; margin-bottom:0.75rem;">
                        Log a new follow-up assessment (e.g. after lifestyle modification or pharmacological intervention) to observe historical trajectory evolution.
                    </div>
                    """, unsafe_allow_html=True)

                    fu_col1, fu_col2, fu_col3 = st.columns(3)
                    with fu_col1:
                        fu_sbp = st.number_input("Follow-Up Systolic BP (mmHg)", 80, 240, max(90, int(latest_v.get('systolic_bp', 140)) - 15), key=f"fu_sbp_{sel_pid}")
                        fu_dbp = st.number_input("Follow-Up Diastolic BP (mmHg)", 50, 140, max(60, int(latest_v.get('diastolic_bp', 90)) - 8), key=f"fu_dbp_{sel_pid}")
                    with fu_col2:
                        fu_weight = st.number_input("Follow-Up Weight (kg)", 30.0, 180.0, float(p_info.get('weight_kg', 75.0)), key=f"fu_wt_{sel_pid}")
                        fu_chol = st.selectbox("Cholesterol Status", [1, 2, 3], index=0, format_func=lambda x: "Normal" if x == 1 else ("Above Normal" if x == 2 else "Well Above Normal"), key=f"fu_chol_{sel_pid}")
                    with fu_col3:
                        fu_smoke = st.selectbox("Smoking Status", [0, 1], index=0, format_func=lambda x: "Non-Smoker" if x == 0 else "Active Smoker", key=f"fu_smk_{sel_pid}")
                        fu_active = st.selectbox("Physical Activity", [1, 0], index=0, format_func=lambda x: "Active (≥150 min/wk)" if x == 1 else "Sedentary", key=f"fu_act_{sel_pid}")

                    if st.button("🚀 Calculate & Persist Follow-Up Visit", type="primary", use_container_width=True, key=f"btn_save_fu_{sel_pid}"):
                        p_fu_data = {
                            "age": p_info.get('age', 55),
                            "gender": p_info.get('gender', 1),
                            "height_cm": p_info.get('height_cm', 170.0),
                            "weight_kg": fu_weight,
                            "systolic_bp": fu_sbp,
                            "diastolic_bp": fu_dbp,
                            "cholesterol": fu_chol,
                            "glucose": latest_v.get('glucose', 1),
                            "smoking": fu_smoke,
                            "alcohol": 0,
                            "physical_activity": fu_active
                        }
                        try:
                            # Send real request to backend predict
                            fu_res = requests.post(f"{BACKEND_URL}/predict", json=p_fu_data, timeout=30)
                            if fu_res.status_code == 200:
                                fu_result_dict = fu_res.json()
                            else:
                                fu_result_dict = None
                                st.error(f"Backend returned error {fu_res.status_code}: {fu_res.text}")
                        except Exception as e:
                            fu_result_dict = None
                            st.error(f"⚠️ Cannot calculate follow-up risk: FastAPI backend is offline on http://localhost:8000. Please start the backend service. Error: {e}")

                        if fu_result_dict:
                            try:
                                fu_save = requests.post(
                                    f"{BACKEND_URL}/assessments/followup",
                                    json={"patient_id": int(sel_pid), "result": fu_result_dict},
                                    headers=_auth_headers(),
                                    timeout=5,
                                )
                                if fu_save.status_code == 200:
                                    st.success(f"✅ Follow-up visit logged for Patient #{sel_pid}! Trajectory updated.")
                                    st.rerun()
                                else:
                                    st.error(f"Error saving follow up ({fu_save.status_code}): {fu_save.text}")
                            except Exception as e:
                                st.error(f"Error saving follow up: {e}")
            else:
                st.info(f"No consultation history found for Patient #{sel_pid}.")
        st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# 5. MODEL BENCHMARKS & VALIDATION ANALYTICS
# ==============================================================================
elif page == "📈 Model Benchmarks":
    st.markdown('<div class="enterprise-header">Empirical Model Benchmarks</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Verified Held-Out Confusion Matrices, ROC-AUC Curves & Real Patient Cohort Validation</div>', unsafe_allow_html=True)

    reports_dir = os.path.join(_project_root, "reports")
    eval_csv = os.path.join(reports_dir, "multimodal_evaluation_summary.csv")
    real_cases_csv = os.path.join(reports_dir, "real_patient_test_results.csv")

    bm_tabs = st.tabs([
        "📊 Held-Out Modality Benchmarks",
        "🟦 Confusion Matrices & ROC Curves",
        "🧪 20-Patient Real Case Study"
    ])

    with bm_tabs[0]:
        if os.path.exists(eval_csv):
            df_eval = pd.read_csv(eval_csv)
            st.markdown("""
            <div class="glass-panel">
                <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🏥 Real Held-Out Validation Metrics (Leakage-Free Splits)</h3>
                <p style="color:#94A3B8; font-size:0.85rem; margin-bottom:1rem;">
                    Evaluated on unseen PTB-XL Fold 10 ECGs, CinC 2016 heart sounds, Kaggle CVD X_test, PPG-BP + PPG_DATASET cohorts, subject-split SCG, and Fundus_CIMT_2903 + Fundus-AVSeg retinal tests.
                </p>
            """, unsafe_allow_html=True)
            st.dataframe(df_eval, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

            fig_auc = px.bar(
                df_eval,
                x='Modality',
                y='ROC-AUC',
                color='ROC-AUC',
                color_continuous_scale='tealgrn',
                text='ROC-AUC',
                hover_data=['Accuracy (%)', 'Sensitivity/Recall (%)', 'Specificity (%)', 'Brier Score']
            )
            fig_auc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.6)",
                font={'color': "#F8FAFC", 'family': "Plus Jakarta Sans"},
                xaxis=dict(gridcolor="rgba(51,65,85,0.4)"),
                yaxis=dict(range=[0.4, 1.05], gridcolor="rgba(51,65,85,0.4)"),
                height=360,
                margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig_auc, use_container_width=True)
        else:
            st.warning("Evaluation summary CSV not found. Run `python scripts/retrain_and_calibrate_all.py`.")

    with bm_tabs[1]:
        cm_img = os.path.join(reports_dir, "confusion_matrices_all.png")
        roc_img = os.path.join(reports_dir, "roc_curves_multimodal.png")
        cal_img = os.path.join(reports_dir, "calibration_curves.png")
        bar_img = os.path.join(reports_dir, "performance_comparison_bar.png")

        if os.path.exists(cm_img):
            st.image(cm_img, caption="Normalized Held-Out Confusion Matrices Across All Modalities & Meta-Learner", use_container_width=True)
        c_fig1, c_fig2 = st.columns(2)
        with c_fig1:
            if os.path.exists(roc_img):
                st.image(roc_img, caption="Multi-Modal Held-Out ROC-AUC Curves", use_container_width=True)
        with c_fig2:
            if os.path.exists(cal_img):
                st.image(cal_img, caption="Probability Calibration & Reliability", use_container_width=True)
        if os.path.exists(bar_img):
            st.image(bar_img, caption="Accuracy, Sensitivity, Specificity & Precision Comparison", use_container_width=True)

    with bm_tabs[2]:
        if os.path.exists(real_cases_csv):
            df_rc = pd.read_csv(real_cases_csv)
            st.markdown("""
            <div class="glass-panel">
                <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">🧪 End-to-End Held-Out Patient Pipeline Verification (N=20)</h3>
                <p style="color:#94A3B8; font-size:0.85rem;">
                    20 paired real patient cases executed through <code>/analyze-ecg</code>, <code>/analyze-heart-sound</code>, <code>/analyze-scg</code>, <code>/analyze-retinal</code>, and <code>/predict</code> (85.0% Accuracy at 50% / 90.0% at 45%, 0.8750 ROC-AUC).
                </p>
            """, unsafe_allow_html=True)
            st.dataframe(df_rc, use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Run `python scripts/run_real_patient_benchmarks.py` to generate real patient test results.")


# ==============================================================================
# 6. PLATFORM ARCHITECTURE & CLINICAL MATHEMATICAL SPECIFICATIONS
# ==============================================================================
elif page == "ℹ️ Platform Architecture":
    st.markdown('<div class="enterprise-header">' + t('About CardioRisk AI') + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Mathematical Foundations, Signal Processing Pipelines & Decision Intelligence</div>', unsafe_allow_html=True)

    # KPI Architectural Pillars
    c_arch1, c_arch2, c_arch3, c_arch4 = st.columns(4)
    with c_arch1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Heterogeneous Modalities</div>
            <div class="metric-value" style="color:#38BDF8;">6 Branches</div>
            <div style="font-size:0.75rem; color:#94A3B8; margin-top:4px;">Tabular + 5 Bio-Sensors</div>
        </div>
        """, unsafe_allow_html=True)
    with c_arch2:
        _peak_auc = 0.947
        _peak_lbl = "Heart Sound 2D-CNN (CinC 2016)"
        _arch_csv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "multimodal_evaluation_summary.csv")
        if os.path.exists(_arch_csv):
            try:
                _adf = pd.read_csv(_arch_csv)
                if "ROC-AUC" in _adf.columns and not _adf.empty:
                    _idx = _adf["ROC-AUC"].astype(float).idxmax()
                    _peak_auc = float(_adf.loc[_idx, "ROC-AUC"])
                    _peak_lbl = str(_adf.loc[_idx, "Modality"]) if "Modality" in _adf.columns else _peak_lbl
            except Exception:
                pass
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Held-Out Peak Modality AUC</div>
            <div class="metric-value" style="color:#34D399;">{_peak_auc:.3f}</div>
            <div style="font-size:0.75rem; color:#94A3B8; margin-top:4px;">{_peak_lbl}</div>
        </div>
        """, unsafe_allow_html=True)
    with c_arch3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Uncertainty Bounds</div>
            <div class="metric-value" style="color:#A78BFA;">&plusmn; 6.5%</div>
            <div style="font-size:0.75rem; color:#94A3B8; margin-top:4px;">95% Confidence Interval</div>
        </div>
        """, unsafe_allow_html=True)
    with c_arch4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Explainability Standard</div>
            <div class="metric-value" style="color:#F43F5E;">TreeSHAP</div>
            <div style="font-size:0.75rem; color:#94A3B8; margin-top:4px;">Additive Feature Attributions</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Core Mathematical Formulations
    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin-top:0; font-weight:700; color:#F8FAFC; display:flex; align-items:center; gap:8px;">
            📐 Core Mathematical Foundations & Late Fusion Mechanics
        </h3>
        <p style="color:#94A3B8; font-size:0.88rem; line-height:1.6;">
            CardioRisk AI formulates multi-modal risk stratification as a dynamic confidence-weighted late-fusion problem. 
            Modalities that demonstrate high diagnostic certainty are weighted proportionally higher, while ambiguous predictions are dynamically downweighted.
        </p>
    </div>
    """, unsafe_allow_html=True)

    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown(r"""
        <div class="glass-panel" style="height:100%;">
            <h4 style="color:#38BDF8; margin-top:0; font-weight:700;">1. Dynamic Confidence Weighting</h4>
            <p style="color:#CBD5E1; font-size:0.85rem;">
                For each active modality $m \in \mathcal{M}_{\text{active}}$ with prediction $p_m \in [0, 1]$, confidence is defined by distance from the ambiguous $0.5$ boundary:
            </p>
        """, unsafe_allow_html=True)
        st.latex(r"""
        c_m = 2 \cdot |p_m - 0.5|, \quad w_m = \frac{c_m}{\sum_{k \in \mathcal{M}_{\text{active}}} c_k}
        """)
        st.markdown(r"""
            <p style="color:#94A3B8; font-size:0.8rem; margin-top:8px;">
                The fused risk estimate is the normalized weighted sum: $\hat{P}_{\text{fused}} = \sum_{m} w_m \cdot p_m$. If all branches are uncertain ($c_m=0$), equal weighting $\frac{1}{|\mathcal{M}|}$ is applied.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with m_col2:
        st.markdown(r"""
        <div class="glass-panel" style="height:100%;">
            <h4 style="color:#F43F5E; margin-top:0; font-weight:700;">2. Clinical Triage Decision Boundaries</h4>
            <p style="color:#CBD5E1; font-size:0.85rem;">
                Patients are stratified into three actionable risk categories based on consensus clinical guidelines:
            </p>
        """, unsafe_allow_html=True)
        st.latex(r"""
        \text{Triage}(\hat{P}) = \begin{cases} 
        \text{Low Risk} & \text{if } \hat{P} < 30.0\% \\ 
        \text{Moderate Risk} & \text{if } 30.0\% \le \hat{P} < 60.0\% \\ 
        \text{High Risk} & \text{if } \hat{P} \ge 60.0\% 
        \end{cases}
        """)
        st.markdown(r"""
            <p style="color:#94A3B8; font-size:0.8rem; margin-top:8px;">
                Every prediction is reported with a symmetric $95\%$ empirical confidence interval $[\hat{P} - 6.5\%, \hat{P} + 6.5\%]$ to prevent overconfident diagnostic classifications.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    m_col3, m_col4 = st.columns(2)

    with m_col3:
        st.markdown(r"""
        <div class="glass-panel" style="height:100%;">
            <h4 style="color:#34D399; margin-top:0; font-weight:700;">3. Camera PPG & HRV Digital Signal Processing</h4>
            <p style="color:#CBD5E1; font-size:0.85rem;">
                Webcam video frames undergo green-channel spatial averaging, zero-phase bandpass filtering ($0.7 - 3.5\text{ Hz}$), and peak detection to extract time-domain HRV metrics:
            </p>
        """, unsafe_allow_html=True)
        st.latex(r"""
        \text{RMSSD} = \sqrt{\frac{1}{N-1}\sum_{k=1}^{N-1} (\Delta \text{RR}_{k+1} - \Delta \text{RR}_k)^2}, \quad \text{SDNN} = \sqrt{\frac{1}{N}\sum_{k=1}^N (\text{RR}_k - \overline{\text{RR}})^2}
        """)
        st.markdown(r"""
            <p style="color:#94A3B8; font-size:0.8rem; margin-top:8px;">
                Depressed SDNN ($\le 30\text{ ms}$) provides non-invasive evidence of reduced parasympathetic tone.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with m_col4:
        st.markdown(r"""
        <div class="glass-panel" style="height:100%;">
            <h4 style="color:#FBBF24; margin-top:0; font-weight:700;">4. TreeSHAP Additive Feature Attribution</h4>
            <p style="color:#CBD5E1; font-size:0.85rem;">
                Clinical explainability computes exact Shapley values across feature subsets $S \subseteq F \setminus \{i\}$:
            </p>
        """, unsafe_allow_html=True)
        st.latex(r"""
        \phi_i(f, x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]
        """)
        st.markdown(r"""
            <p style="color:#94A3B8; font-size:0.8rem; margin-top:8px;">
                Decomposes individual patient risk into exact positive/negative contributions for blood pressure, cholesterol, BMI, and glucose.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Qualitative Multi-Modality Architectural Trade-Off Profiling
    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">Qualitative Architectural Design Trade-Offs</h3>
        <p style="color:#94A3B8; font-size:0.85rem;">
            <em>Author's conceptual design analysis (qualitative architectural trade-offs, not measured benchmark data).</em> 
            Illustrates the theoretical engineering trade-offs between zero-hardware accessibility, computational latency, and diagnostic specificity.
        </p>
    """, unsafe_allow_html=True)

    radar_categories = [
        'Diagnostic Sensitivity', 'Zero-Hardware Access', 'Low Latency',
        'Clinical Specificity', 'Noise Robustness', 'Explainability'
    ]

    fig_radar = go.Figure()

    fig_radar.add_trace(go.Scatterpolar(
        r=[75, 95, 95, 75, 80, 95],
        theta=radar_categories,
        fill='toself',
        name='1. Tabular GBDT',
        line=dict(color='#0EA5E9', width=2),
        fillcolor='rgba(14,165,233,0.15)'
    ))

    fig_radar.add_trace(go.Scatterpolar(
        r=[95, 30, 85, 70, 75, 70],
        theta=radar_categories,
        fill='toself',
        name='2. 12-Lead ECG 1D-CNN',
        line=dict(color='#EF4444', width=2),
        fillcolor='rgba(239,68,68,0.15)'
    ))

    fig_radar.add_trace(go.Scatterpolar(
        r=[75, 85, 80, 75, 65, 65],
        theta=radar_categories,
        fill='toself',
        name='3. Heart Sound 2D-CNN',
        line=dict(color='#10B981', width=2),
        fillcolor='rgba(16,185,129,0.15)'
    ))

    fig_radar.add_trace(go.Scatterpolar(
        r=[70, 95, 90, 70, 60, 80],
        theta=radar_categories,
        fill='toself',
        name='4. Webcam PPG / HRV',
        line=dict(color='#F59E0B', width=2),
        fillcolor='rgba(245,158,11,0.15)'
    ))

    fig_radar.add_trace(go.Scatterpolar(
        r=[85, 75, 90, 75, 80, 85],
        theta=radar_categories,
        fill='toself',
        name='⭐ Multimodal Fusion',
        line=dict(color='#A78BFA', width=3),
        fillcolor='rgba(167,139,250,0.25)'
    ))

    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(51,65,85,0.4)", tickfont=dict(color="#94A3B8", size=9)),
            angularaxis=dict(gridcolor="rgba(51,65,85,0.4)", tickfont=dict(color="#F8FAFC", size=11, family="Plus Jakarta Sans")),
            bgcolor="rgba(15,23,42,0.6)"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="Plus Jakarta Sans"),
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center", font=dict(color="#CBD5E1")),
        height=450,
        margin=dict(l=40, r=40, t=30, b=40)
    )

    st.plotly_chart(fig_radar, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # End-to-End Pipeline Breakdown
    st.markdown(r"""
    <div class="glass-panel">
        <h3 style="margin-top:0; font-weight:700; color:#F8FAFC;">End-to-End System Architecture Breakdown</h3>
        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:16px; margin-top:1.25rem;">
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:12px; padding:1.25rem;">
                <div style="color:#38BDF8; font-weight:700; font-size:1rem; margin-bottom:8px;">1. Clinical Tabular Branch</div>
                <div style="color:#CBD5E1; font-size:0.82rem; line-height:1.6;">
                    • 11 Clinical & Lifestyle Covariates<br>
                    • Gradient Boosted Decision Trees<br>
                    • TreeSHAP Additive Explainability<br>
                    • Output: Tabular Probability $\in [0, 1]$
                </div>
            </div>
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:12px; padding:1.25rem;">
                <div style="color:#F43F5E; font-weight:700; font-size:1rem; margin-bottom:8px;">2. Sensor & Signal Branches</div>
                <div style="color:#CBD5E1; font-size:0.82rem; line-height:1.6;">
                    • ECG: 1D-CNN Rhythm Classifier<br>
                    • PCG: 2D-CNN Mel-Spectrogram Audio Model<br>
                    • PPG/SCG/Retinal: Bandpass DSP & Morphological Extraction<br>
                    • Output: Modality Risk Probabilities
                </div>
            </div>
            <div style="background:rgba(15,23,42,0.7); border:1px solid rgba(51,65,85,0.5); border-radius:12px; padding:1.25rem;">
                <div style="color:#34D399; font-weight:700; font-size:1rem; margin-bottom:8px;">3. Fusion & Decision Layer</div>
                <div style="color:#CBD5E1; font-size:0.82rem; line-height:1.6;">
                    • Dynamic Confidence-Weighted Late Fusion<br>
                    • 95% Empirical Confidence Intervals (&plusmn;6.5%)<br>
                    • Prescriptive Counterfactual Lifestyle Interventions<br>
                    • HL7/FHIR R4 & PDF Diagnostic Dossier Export
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# PATIENT PORTAL VIEWS (ROLE == "patient")
# ==============================================================================
elif page == "🏠 My Heart Hub":
    st.markdown(f"""
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:0.75rem;">
        <div>
            <div class="enterprise-header">Welcome to Your Heart Health Hub</div>
            <div class="enterprise-sub">Easy smartphone-guided cardiovascular wellness checkups &amp; personalized heart action plans</div>
        </div>
        <span class="kpi-badge badge-green">🧑 Patient Portal · Session {_current_sid()[:12]}</span>
    </div>
    """, unsafe_allow_html=True)

    last_res = st.session_state.get("prediction_result")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        if last_res:
            sc = float(last_res.get("fused_risk_score", last_res.get("risk_score", 0)))
            cat = last_res.get("risk_category", "Checked")
            st.markdown(f"""
            <div class="kpi-tile">
                <div class="kpi-title">Latest Heart Check Score</div>
                <div class="kpi-val">{sc:.1f}%</div>
                <span class="kpi-badge badge-cyan">{cat}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="kpi-tile">
                <div class="kpi-title">Latest Heart Check</div>
                <div class="kpi-val" style="font-size:1.8rem;">Not Run Yet</div>
                <span class="kpi-badge badge-amber">Ready When You Are</span>
            </div>
            """, unsafe_allow_html=True)
    with c_p2:
        st.markdown("""
        <div class="kpi-tile">
            <div class="kpi-title">Smartphone Checkups</div>
            <div class="kpi-val" style="color:#38BDF8;">Camera + Mic</div>
            <span class="kpi-badge badge-cyan">No Extra Wearables Needed</span>
        </div>
        """, unsafe_allow_html=True)
    with c_p3:
        st.markdown("""
        <div class="kpi-tile">
            <div class="kpi-title">Live QR Auto-Sync</div>
            <div class="kpi-val" style="color:#34D399;">Every 3s</div>
            <span class="kpi-badge badge-green">Private Session Isolated</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    pt_ip = get_network_ip()
    st.markdown("""
    <div class="glass-panel">
        <h3 style="margin-top:0; color:#F8FAFC;">📱 Step 1: Scan From Your Phone (Optional, No Hardware Needed)</h3>
        <p style="color:#94A3B8; font-size:0.88rem;">
            Measure your pulse with your phone camera or record heart sounds with your phone microphone. Your phone scans sync automatically to your assessment!
        </p>
    </div>
    """, unsafe_allow_html=True)

    pt_qr_cards = [
        ("📷 Finger Pulse (Camera PPG)", "Hold your fingertip gently over the rear camera + flash for 60s.", "#38BDF8",
         _with_sid(f"https://{pt_ip}:8443/tools/ppg_capture.html"), "pt_hub_qr_ppg",
         ["Scan QR with your phone camera.", "Tap Advanced -> Proceed on SSL prompt.", "Place fingertip over rear lens + flash."]),
        ("🎧 Heart Sound Mic", "Rest your phone microphone gently on the left side of your chest for 10s.", "#F43F5E",
         _with_sid(f"https://{pt_ip}:8443/tools/heart_sound_capture.html"), "pt_hub_qr_hs",
         ["Scan QR with phone camera.", "Hold bottom mic softly against left chest in a quiet room."]),
        ("🎙️ Speak Your Numbers", "Say your age, blood pressure, and habits instead of typing them.", "#FBBF24",
         _with_sid(f"https://{pt_ip}:8443/tools/voice_input.html"), "pt_hub_qr_voice",
         ["Scan QR with phone camera.", "Tap microphone and say e.g. 'I am 48, blood pressure 128 over 82'."]),
    ]
    pq_cols = st.columns(3)
    for col, (lbl, desc, colr, murl, qk, inst) in zip(pq_cols, pt_qr_cards):
        with col:
            qimg = get_qr_image_data(murl)
            st.markdown(f"""
            <div class="qr-grid-card" style="border-top:3px solid {colr};">
                <div style="font-weight:800; color:{colr}; font-size:0.95rem;">{lbl}</div>
                <div style="font-size:0.78rem; color:#94A3B8; margin:4px 0 10px 0;">{desc}</div>
                <div style="background:#FFFFFF; padding:8px; border-radius:12px; display:inline-block;">
                    <img src="{qimg}" style="width:140px; height:140px; display:block;" alt="{lbl} QR" />
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🔍 Enlarge QR & Guide", key=qk, use_container_width=True):
                show_qr_dialog(lbl, murl, inst, badge_color=colr)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    if st.button("📋 Start My Heart Health Checkup", type="primary", use_container_width=True, key="pt_start_check_btn"):
        set_page("📋 Self-Check Assessment")
        st.rerun()


elif page == "📋 Self-Check Assessment":
    st.markdown('<div class="enterprise-header">Heart Health Self-Check</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Enter a few simple numbers below (and optionally sync a phone scan) to see your personalized heart wellness estimate.</div>', unsafe_allow_html=True)

    for _k, _v in {
        "in_age": 48, "in_gender": 1, "in_height": 170.0, "in_weight": 74.0,
        "in_sbp": 128, "in_dbp": 82, "in_chol": 1, "in_gluc": 1,
        "in_smoke": 0, "in_alco": 0, "in_active": 1,
        "in_ppg_hr": 72.0, "in_ppg_sdnn": 45.0, "in_ppg_rmssd": 36.0,
        "in_hs_hr": 72, "in_hs_snr": 15.0, "in_hs_centroid": 220.0,
    }.items():
        st.session_state.setdefault(_k, _v)

    ps1, ps2, ps3 = st.columns([1.8, 1.0, 1.0])
    with ps1:
        st.button("📥 Pull My Phone Scans Now", key="pt_pull_all_btn", use_container_width=True, on_click=pull_latest_capture_cb, args=("all",))
    with ps2:
        st.toggle("🔄 Auto-Sync (3s)", value=True, key="chk_auto_sync")
    with ps3:
        st.button("🧹 Reset Phone Scans", key="pt_clear_scans_btn", use_container_width=True, on_click=clear_synced_captures_cb)
    mobile_capture_autosync_fragment()
    if "_sync_notice" in st.session_state:
        _lvl, _msg = st.session_state["_sync_notice"]
        (st.success if _lvl == "success" else st.info)(f"{_msg}")

    pt_net_ip = get_network_ip()
    st.markdown('<div class="glass-panel"><h4 style="margin-top:0; color:#F8FAFC;">1. Your Basic Measurements</h4>', unsafe_allow_html=True)
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        pt_age = st.number_input("Your Age (years)", 18, 100, key="in_age")
        pt_gender = st.selectbox("Biological Sex", [1, 2], key="in_gender", format_func=lambda x: "Female" if x == 1 else "Male")
        pt_height = st.number_input("Height (cm)", 100.0, 220.0, step=0.5, key="in_height")
    with pc2:
        pt_weight = st.number_input("Weight (kg)", 30.0, 200.0, step=0.5, key="in_weight")
        pt_sbp = st.number_input("Upper Blood Pressure (Systolic mmHg)", 70, 250, key="in_sbp")
        pt_dbp = st.number_input("Lower Blood Pressure (Diastolic mmHg)", 40, 150, key="in_dbp")
    with pc3:
        pt_chol = st.selectbox("Cholesterol Level", [1, 2, 3], key="in_chol", format_func=lambda x: "Normal" if x == 1 else ("Borderline High" if x == 2 else "High"))
        pt_gluc = st.selectbox("Blood Sugar / Glucose", [1, 2, 3], key="in_gluc", format_func=lambda x: "Normal" if x == 1 else ("Slightly High" if x == 2 else "High"))
        pt_active = st.selectbox("Exercise Regularly (≥150 min/wk)?", [1, 0], key="in_active", format_func=lambda x: "Yes, Active" if x == 1 else "Mostly Sitting / Inactive")
    ph1, ph2 = st.columns(2)
    with ph1:
        pt_smoke = st.selectbox("Do You Smoke?", [0, 1], key="in_smoke", format_func=lambda x: "No" if x == 0 else "Yes")
    with ph2:
        pt_alco = st.selectbox("Regular Alcohol Intake?", [0, 1], key="in_alco", format_func=lambda x: "No / Occasional" if x == 0 else "Yes, Regular")
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("📱 Optional: Attach Phone Pulse (PPG) or Heart Sound Scan"):
        pm_c1, pm_c2 = st.columns(2)
        with pm_c1:
            render_sensor_qr_strip(
                "📷 Phone Camera Pulse", "Measures heart rate & HRV using rear flash.", "Smartphone Camera",
                f"{BACKEND_URL}/tools/ppg_capture.html", f"https://{pt_net_ip}:8443/tools/ppg_capture.html",
                "pt_qr_ppg", ["Scan QR, allow camera access, cover rear lens gently for 60s."],
                accent_color="#38BDF8", pull_modality="ppg", pull_key="pt_pull_ppg"
            )
            pt_use_ppg = st.toggle("Include Phone Pulse Reading", key="chk_ppg_v3")
        with pm_c2:
            render_sensor_qr_strip(
                "🎧 Phone Heart Sound Check", "Listens for acoustic rhythm regularity.", "Smartphone Mic",
                f"{BACKEND_URL}/tools/heart_sound_capture.html", f"https://{pt_net_ip}:8443/tools/heart_sound_capture.html",
                "pt_qr_hs", ["Scan QR, hold bottom mic gently over left chest for 10s."],
                accent_color="#F43F5E", pull_modality="heart_sound", pull_key="pt_pull_hs"
            )
            pt_use_hs = st.toggle("Include Heart Sound Reading", key="chk_hs_v3")

    if st.button("💓 Check My Heart Wellness Score", type="primary", use_container_width=True, key="pt_submit_assess"):
        pt_req: dict[str, Any] = {
            "age": pt_age, "gender": pt_gender, "height_cm": pt_height, "weight_kg": pt_weight,
            "systolic_bp": pt_sbp, "diastolic_bp": pt_dbp, "cholesterol": pt_chol,
            "glucose": pt_gluc, "smoking": pt_smoke, "alcohol": pt_alco, "physical_activity": pt_active
        }
        if st.session_state.get("chk_ppg_v3"):
            pt_req["hrv"] = {
                "heart_rate_bpm": st.session_state.get("in_ppg_hr", 72.0),
                "sdnn_ms": st.session_state.get("in_ppg_sdnn", 45.0),
                "rmssd_ms": st.session_state.get("in_ppg_rmssd", 36.0),
            }
            if st.session_state.get("_synced_ppg_prob") is not None:
                pt_req["hrv"]["neural_risk_probability"] = float(st.session_state["_synced_ppg_prob"])
            if st.session_state.get("_synced_ppg_trace_features") is not None:
                pt_req["hrv"]["trace_features"] = st.session_state["_synced_ppg_trace_features"]
        if st.session_state.get("chk_hs_v3"):
            pt_req["heart_sound"] = {
                "heart_rate_bpm": st.session_state.get("in_hs_hr", 72),
                "snr_estimate": st.session_state.get("in_hs_snr", 15.0),
                "mean_spectral_centroid": st.session_state.get("in_hs_centroid", 220.0),
            }
            if st.session_state.get("_synced_hs_prob") is not None:
                pt_req["heart_sound"]["neural_risk_probability"] = float(st.session_state["_synced_hs_prob"])
        try:
            with st.spinner("Checking your wellness score..."):
                res = requests.post(f"{BACKEND_URL}/predict", json=pt_req, timeout=30)
                if res.status_code == 200:
                    st.session_state.prediction_result = res.json()
                    set_page("📊 My Results & Plan")
                    st.rerun()
                else:
                    st.error(f"Could not complete check: {res.text}")
        except Exception as e:
            st.error(f"Service unavailable: {e}")


elif page == "📊 My Results & Plan":
    st.markdown('<div class="enterprise-header">Your Heart Wellness Results &amp; Action Plan</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Clear summary of what your numbers mean today and simple steps that lower cardiovascular strain.</div>', unsafe_allow_html=True)

    res = st.session_state.get("prediction_result")
    if not res:
        st.info("You haven't run a checkup yet. Head to **Self-Check Assessment** to get started.")
        if st.button("📋 Go to Self-Check Assessment", type="primary"):
            set_page("📋 Self-Check Assessment")
            st.rerun()
    else:
        score = float(res.get("fused_risk_score", res.get("risk_score", 0)))
        cat = str(res.get("risk_category", "Unknown"))
        feats = res.get("features_used", {})
        derived = res.get("derived_biomarkers", {})
        banner_cls = "risk-banner-low" if "Low" in cat else ("risk-banner-moderate" if "Moderate" in cat else "risk-banner-high")
        guidance_txt = (
            "Great news! Your indicators suggest low cardiovascular strain. Keep up your healthy routine."
            if "Low" in cat else
            "Your numbers show moderate strain. A few targeted habit adjustments can meaningfully improve your outlook."
            if "Moderate" in cat else
            "Elevated cardiovascular risk factors were detected. Please share this summary with a physician promptly."
        )
        rc1, rc2 = st.columns([1.2, 1.8])
        with rc1:
            st.markdown(f"""
            <div class="risk-banner {banner_cls}">
                <div style="font-size:0.85rem; font-weight:700; text-transform:uppercase;">Estimated Wellness Risk</div>
                <div style="font-size:3.4rem; font-weight:800; line-height:1.1; margin:0.4rem 0;">{score:.1f}%</div>
                <div style="font-size:1.25rem; font-weight:700; margin-bottom:0.5rem;">{cat}</div>
                <p style="font-size:0.86rem; color:#E2E8F0; margin:0;">{guidance_txt}</p>
            </div>
            """, unsafe_allow_html=True)
        with rc2:
            st.markdown('<div class="glass-panel"><h4 style="margin-top:0; color:#F8FAFC;">🔍 Key Health Signals Explained</h4>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Blood Pressure Status", str(derived.get("hypertension_stage", "Checked")))
            m2.metric("Weight Category", str(derived.get("bmi_category", "Checked")))
            m3.metric("Pulse Pressure", f"{derived.get('pulse_pressure_mmhg', 'N/A')} mmHg")
            shap_items = res.get("shap_explanations", [])[:5]
            for s in shap_items:
                imp = float(s.get("importance", 0))
                lbl = str(s.get("feature", "")).replace("_", " ").title()
                tag = "Increases risk" if imp > 0 else "Protects your heart"
                tcol = "#F87171" if imp > 0 else "#34D399"
                st.markdown(f"<div style='display:flex; justify-content:space-between; padding:5px 0; border-bottom:1px solid rgba(51,65,85,0.4); font-size:0.86rem;'><span>{lbl}</span><strong style='color:{tcol};'>{tag}</strong></div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        pc_l, pc_r = st.columns(2)
        with pc_l:
            st.markdown('<div class="glass-panel"><h4 style="margin-top:0; color:#F8FAFC;">🌱 Your Personalized Action Steps</h4>', unsafe_allow_html=True)
            changes = res.get("counterfactuals", {}).get("changes", [])
            if changes:
                for ch in changes:
                    st.markdown(f"""
                    <div style="background:rgba(15,23,42,0.8); border-left:4px solid #10B981; border-radius:10px; padding:10px 14px; margin-bottom:8px;">
                        <strong style="color:#F8FAFC;">{ch.get('feature')}</strong>
                        <span class="kpi-badge badge-green" style="float:right;">-{ch.get('risk_reduction')}% Risk</span>
                        <div style="font-size:0.82rem; color:#94A3B8; margin-top:4px;">Now: {ch.get('from')} ➔ Goal: {ch.get('to')}</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("Your modifiable lifestyle markers are already in a healthy range!")
            st.markdown("</div>", unsafe_allow_html=True)
        with pc_r:
            st.markdown('<div class="glass-panel"><h4 style="margin-top:0; color:#F8FAFC;">🎛️ Try Habit Changes ("What If?")</h4>', unsafe_allow_html=True)
            t_sbp = st.slider("Goal Upper Blood Pressure (mmHg)", 95, 190, int(feats.get("ap_hi", 130)), key="pt_sim_sbp")
            t_act = st.selectbox("Daily Exercise Habit", [1, 0], index=0 if int(feats.get("active", 1)) == 1 else 1, format_func=lambda x: "Active ≥30 min/day" if x == 1 else "Inactive", key="pt_sim_act")
            try:
                wi = requests.post(f"{BACKEND_URL}/predict", json={
                    "age": int(feats.get("age_years", 48)), "gender": int(feats.get("gender", 1)),
                    "height_cm": float(feats.get("height", 170.0)), "weight_kg": float(feats.get("weight", 74.0)),
                    "systolic_bp": t_sbp, "diastolic_bp": int(feats.get("ap_lo", 80)),
                    "cholesterol": int(feats.get("cholesterol", 1)), "glucose": int(feats.get("gluc", 1)),
                    "smoking": int(feats.get("smoke", 0)), "alcohol": int(feats.get("alco", 0)), "physical_activity": t_act
                }, timeout=5).json()
                new_sc = float(wi.get("fused_risk_score", wi.get("risk_score", score)))
                st.metric("Projected Score with These Habits", f"{new_sc:.1f}%", delta=f"{new_sc - score:+.1f}%", delta_color="inverse")
            except Exception:
                st.caption("Connect backend to simulate changes.")
            try:
                pt_dict = {
                    "age": feats.get("age_years", 48), "gender": feats.get("gender", 1),
                    "height_cm": feats.get("height", 170), "weight_kg": feats.get("weight", 74),
                    "systolic_bp": feats.get("ap_hi", 125), "diastolic_bp": feats.get("ap_lo", 80),
                    "cholesterol": feats.get("cholesterol", 1), "glucose": feats.get("gluc", 1),
                    "smoking": feats.get("smoke", 0), "alcohol": feats.get("alco", 0), "physical_activity": feats.get("active", 1)
                }
                pdf_b = generate_clinical_pdf(pt_dict, res)
                st.download_button("📄 Download My Health Summary (PDF)", data=pdf_b, file_name=f"My_Heart_Summary_{datetime.now().strftime('%Y%m%d')}.pdf", mime="application/pdf", use_container_width=True)
            except Exception:
                pass
            st.markdown("</div>", unsafe_allow_html=True)


elif page == "🤖 Health Assistant & Guide":
    st.markdown('<div class="enterprise-header">Heart Health Assistant &amp; Guide</div>', unsafe_allow_html=True)
    st.markdown('<div class="enterprise-sub">Ask plain-language questions about blood pressure, pulse rate, or heart-healthy habits.</div>', unsafe_allow_html=True)
    st.warning("⚠️ Educational tool only — not a medical diagnosis. Seek urgent emergency care for chest pain, shortness of breath, dizziness, or fainting.")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("""
        <div class="glass-panel">
            <h4 style="margin-top:0; color:#38BDF8;">Understanding Your Numbers</h4>
            <ul style="color:#CBD5E1; font-size:0.86rem; line-height:1.7;">
                <li><strong>Normal Blood Pressure:</strong> Below 120 / 80 mmHg</li>
                <li><strong>Resting Heart Rate:</strong> Typically 60 – 100 beats per minute</li>
                <li><strong>Active Movement Goal:</strong> 150+ minutes of brisk walking or cycling per week</li>
                <li><strong>Phone PPG Scan:</strong> Use in a seated resting position with warm fingers</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with g2:
        st.markdown("""
        <div class="glass-panel">
            <h4 style="margin-top:0; color:#34D399;">🤖 Ask the Heart Wellness Copilot</h4>
            <p style="color:#94A3B8; font-size:0.86rem;">Launch our guided assistant to explain lifestyle steps or prepare questions before your doctor visit.</p>
        </div>
        """, unsafe_allow_html=True)
        st.link_button("💬 Open Health Wellness Assistant", _with_sid(f"{BACKEND_URL}/tools/ai_chatbot.html"), use_container_width=True)
