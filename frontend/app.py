"""Responsive Streamlit front-end for Real-Time Video KYC & Identity Audit."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import av
import cv2
import numpy as np
import requests
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, WebRtcMode, webrtc_streamer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.liveness import analyze_frame, annotate_frame

def _api_base() -> str:
    """Support local URLs and Render's private service hostname without hard-coding a deployment URL."""
    configured = os.getenv("KYC_API_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    host = os.getenv("KYC_API_HOST", "localhost:8000").strip()
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/")


from cloud_bootstrap import ensure_embedded_api; API_BASE = ensure_embedded_api("otp-exempt-v2") or _api_base()
STEPS = ["1. Sign In & Verify", "2. Live Liveness", "3. ID Document", "4. Identity Audit", "5. Report & Log"]
DOC_TYPES = ["Auto-detect", "Passport", "Driver's Licence", "Aadhaar Card", "Student ID", "Voter ID", "PAN Card"]

st.set_page_config(
    page_title="VeriLocal KYC — On-Device Identity Audit",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Minimal, clean, responsive styling (no neon AI gradients)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
        /* Force readable contrast for Streamlit widgets in light and dark browser themes. */
    .stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] *,
    .stApp [data-testid="stRadio"] label, .stApp [data-testid="stRadio"] label *,
    .stApp [role="radiogroup"] label, .stApp [role="radiogroup"] label *,
    .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] * {
        color: #334155 !important; -webkit-text-fill-color: #334155 !important; opacity: 1 !important;
    }
    .stApp [data-testid="stTextInput"] input, .stApp [data-testid="stNumberInput"] input,
    .stApp [data-testid="stTextArea"] textarea {
        background-color: #FFFFFF !important; color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important; border-color: #94A3B8 !important;
    }
    .stApp [data-testid="stTextInput"] input::placeholder,
    .stApp [data-testid="stNumberInput"] input::placeholder,
    .stApp [data-testid="stTextArea"] textarea::placeholder {
        color: #64748B !important; -webkit-text-fill-color: #64748B !important; opacity: 1 !important;
    }
    .stApp div.stButton > button {
        color: #0F172A !important; -webkit-text-fill-color: #0F172A !important;
        background: #FFFFFF !important; border: 1px solid #94A3B8 !important;
    }
    .stApp div.stButton > button[data-testid="baseButton-primary"] {
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
        background: #E64949 !important; border-color: #E64949 !important;
    }
.stApp {
        background-color: #F7F9FC;
        color: #0F172A;
    }
    .block-container {
        max-width: 820px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    [data-testid="stWidgetLabel"] p,div[data-testid="stRadio"] label,[role="radiogroup"] label{color:#334155!important;opacity:1!important}div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input,div[data-testid="stTextArea"] textarea{background-color:#fff!important;color:#0f172a!important;border-color:#cbd5e1!important}div[data-testid="stTextInput"] input::placeholder,div[data-testid="stTextArea"] textarea::placeholder{color:#64748b!important;opacity:1!important}div.stButton>button{color:#0f172a!important;background-color:#fff!important;border:1px solid #cbd5e1!important}div.stButton>button[data-testid="baseButton-primary"]{color:#fff!important;background:#e64949!important;border-color:#e64949!important}
    @keyframes slideReveal {
        from { opacity: 0; transform: translateX(18px); }
        to { opacity: 1; transform: translateX(0); }
    }
    .kyc-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        animation: slideReveal 0.28s ease-out;
    }
    .kyc-stepper {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
        margin: 0.75rem 0 1.25rem 0;
    }
    .kyc-step {
        flex: 1 1 120px;
        padding: 8px 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        font-weight: 600;
        text-align: center;
        border: 1px solid #E2E8F0;
        background: #FFFFFF;
        color: #64748B;
        transition: all 0.2s ease;
    }
    .kyc-step.active {
        background: #1E3A5F;
        color: #FFFFFF;
        border-color: #1E3A5F;
    }
    .kyc-step.done {
        background: #ECFDF5;
        color: #166534;
        border-color: #BBF7D0;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .pill-live { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
    .pill-spoof { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
    .pill-neutral { background: #E2E8F0; color: #334155; }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
    }
    @media (max-width: 640px) {
        .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
        .kyc-step { flex: 1 1 45%; font-size: 0.72rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "step_idx": 0,
        "auth_token": None,
        "user": None,
        "pending_email": "",
        "pending_phone_required": True,
        "last_api_error": None,
        "auth_flow": "Sign in",
        "liveness_conf": None,
        "liveness_label": None,
        "liveness_ms": None,
        "liveness_token": None,
        "scan_id": None,
        "id_face_found": None,
        "id_fields": {},
        "raw_ocr_text": "",
        "verdict": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


_http = requests.Session()
if "localhost" in API_BASE or "127.0.0.1" in API_BASE:
    _http.trust_env = False


def auth_headers() -> Dict[str, str]:
    tok = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _handle_error(resp: requests.Response) -> None:
    if resp.content:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text or resp.reason
    else:
        detail = resp.reason
    st.session_state["last_api_error"] = {"status": resp.status_code, "detail": str(detail)}
    if resp.status_code == 401 and st.session_state.get("auth_token"):
        st.session_state["auth_token"] = None
        st.session_state["user"] = None
        st.session_state["step_idx"] = 0
        st.error("Your session expired. Please sign in again.")
        return
    st.error(f"Error ({resp.status_code}): {detail}")


def api_post(path: str, **kwargs) -> Optional[Dict[str, Any]]:
    st.session_state["last_api_error"] = None
    try:
        headers = {**auth_headers(), **kwargs.pop("headers", {})}
        resp = _http.post(f"{API_BASE}{path}", timeout=60, headers=headers, **kwargs)
        if resp.status_code >= 400:
            _handle_error(resp)
            return None
        return resp.json()
    except requests.RequestException as exc:
        st.error(f"Cannot reach FastAPI backend at {API_BASE}: {exc}")
        return None


def api_get(path: str, headers: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    try:
        resp = _http.get(f"{API_BASE}{path}", headers={**auth_headers(), **(headers or {})}, timeout=15)
        if resp.status_code >= 400:
            return None
        return resp.json()
    except requests.RequestException:
        return None


def submit_liveness_frames(jpeg_frames: list) -> Optional[Dict[str, Any]]:
    """Send raw frames to the server, which computes the liveness score itself and returns a single-use token."""
    files = [("files", (f"frame{i}.jpg", b, "image/jpeg")) for i, b in enumerate(jpeg_frames)]
    res = api_post("/kyc/liveness", files=files)
    if res:
        if res.get("liveness_token"):
            st.session_state["liveness_token"] = res["liveness_token"]
            st.session_state["liveness_conf"] = res["confidence"]
            st.session_state["liveness_label"] = res["label"]
            st.session_state["liveness_ms"] = res["inference_ms"]
        else:
            st.session_state["liveness_token"] = None
            st.session_state["liveness_conf"] = None
            st.warning(res.get("message", "No usable face found. Try again."))
    return res


class LiveLivenessProcessor(VideoProcessorBase):
    """Real-time ONNX MiniFASNetV2-SE overlay for WebRTC video.

    The overlay is only a live preview. The score that counts is computed again on the SERVER from the
    raw frames captured here (see submit_liveness_frames), so it cannot be forged by the client.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: deque = deque(maxlen=5)
        self._last_kept = 0.0
        self.latest_result: Dict[str, Any] = {
            "face_detected": False,
            "confidence": 0.0,
            "is_live": False,
            "label": "Waiting for frame...",
            "inference_ms": 0.0,
        }

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        try:
            res = analyze_frame(img_bgr)
            annotated = annotate_frame(img_bgr, res)
            now = time.time()
            with self._lock:
                self.latest_result = res
                # keep ~1 frame per 250 ms so the 5 buffered frames span over a second of real video
                if res.get("face_detected") and now - self._last_kept >= 0.25:
                    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if ok:
                        self._frames.append(buf.tobytes())
                        self._last_kept = now
        except Exception:
            annotated = img_bgr
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def get_latest(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.latest_result)

    def get_frames(self) -> list:
        with self._lock:
            return list(self._frames)


def render_stepper() -> None:
    idx = st.session_state["step_idx"]
    done_flags = [
        st.session_state["auth_token"] is not None,
        st.session_state["liveness_conf"] is not None and (st.session_state["liveness_conf"] >= 0.80),
        bool(st.session_state["id_fields"].get("id_number")),
        st.session_state["verdict"] is not None,
        False,
    ]
    html_parts = ['<div class="kyc-stepper">']
    for i, label in enumerate(STEPS):
        cls = "kyc-step"
        if i == idx:
            cls += " active"
        elif done_flags[i]:
            cls += " done"
        html_parts.append(f'<div class="{cls}">{label}</div>')
    html_parts.append("</div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)

    cols = st.columns(len(STEPS))
    for i, col in enumerate(cols):
        if col.button(f"Step {i+1}", key=f"nav_{i}", use_container_width=True):
            st.session_state["step_idx"] = i
            st.rerun()


def switch_to_sign_in() -> None:
    """Widget callback used after a duplicate-account registration attempt."""
    st.session_state["auth_flow"] = "Sign in"


# Header
st.markdown("### VeriLocal KYC — On-Device Video Anti-Spoofing & Identity Audit")
st.caption("Privacy-first verification: live MiniFASNet INT8 liveness + EasyOCR + local Ollama SLM audit trail.")

if st.session_state["user"]:
    u = st.session_state["user"]
    c1, c2 = st.columns([4, 1])
    c1.success(f"Signed in as **{u['full_name']}** ({u['email']})")
    if c2.button("Sign out", use_container_width=True):
        st.session_state["auth_token"] = None
        st.session_state["user"] = None
        st.session_state["step_idx"] = 0
        st.rerun()

render_stepper()
step = st.session_state["step_idx"]

# ==============================================================================
# STEP 0: Sign In / Register & Contact Verification
# ==============================================================================
if step == 0:
    st.markdown('<div class="kyc-card">', unsafe_allow_html=True)
    st.subheader("Secure sign in")
    flow = st.radio("", ["Sign in", "Create account"], horizontal=True, label_visibility="collapsed", key="auth_flow")
    if flow == "Sign in":
        st.caption("Presenter direct sign-in active for mishranaitik7002@gmail.com (no OTP required).")
        with st.form("login_form"):
            login_email = st.text_input("Email address", placeholder="you@example.com", key="login_email")
            login_pw = st.text_input("Password", type="password", placeholder="Enter your password", key="login_pw")
            submit_login = st.form_submit_button("Sign In", type="primary", use_container_width=True)
        if submit_login:
            res = api_post("/auth/login", json={"email": login_email, "password": login_pw})
            if res:
                st.session_state["pending_email"] = ""
                st.session_state["auth_token"] = res["access_token"]
                st.session_state["user"] = res["user"]
                st.session_state["step_idx"] = 1
                st.rerun()
    else:
        st.caption("Create your account and verify your contact details here. Verification codes are never displayed in this app.")
        # Delivery setup guidance is shown with the failure message below.
        with st.form("register_form"):
            r_name = st.text_input("Full legal name", placeholder="Enter your full legal name", key="reg_name")
            r_email = st.text_input("Email address", placeholder="you@example.com", value=st.session_state["pending_email"], key="reg_email")
            r_phone = st.text_input("Phone number (optional unless SMS OTP is enabled)", placeholder="+919876543210", key="reg_phone")
            r_pw = st.text_input("Password (min 8 characters)", type="password", placeholder="At least 8 characters", key="reg_pw")
            submit_register = st.form_submit_button("Create account & send codes", type="primary", use_container_width=True)
        if submit_register:
            res = api_post("/auth/register", json={"full_name": r_name, "email": r_email, "phone": r_phone, "password": r_pw})
            if res:
                if res.get("access_token"):
                    st.session_state["pending_email"] = ""
                    st.session_state["auth_token"] = res["access_token"]
                    st.session_state["user"] = res["user"]
                    st.session_state["step_idx"] = 1
                    st.rerun()
                st.session_state["pending_email"] = res["email"]
                st.session_state["pending_phone_required"] = bool(res.get("phone_required", True))
                st.success(res["msg"]) if res.get("email_sent") and (not res.get("phone_required") or res.get("sms_sent")) else st.info("Account saved, but one or more verification codes could not be delivered.")
                if not res.get("email_sent") or (res.get("phone_required") and not res.get("sms_sent")):
                    st.warning(res.get("note", "Delivery failed. Check the server's SMTP and Twilio configuration, then resend."))
            elif (st.session_state.get("last_api_error") or {}).get("detail") == "An account with this email already exists.":
                st.info("An account already exists for this email. Sign in instead, or use a different email address.")
                st.button("Go to Sign in", use_container_width=True, on_click=switch_to_sign_in)
        if st.session_state["pending_email"]:
            st.divider()
            st.markdown("#### Verify contact details")
            with st.form("verify_form"):
                v_email = st.text_input("Registered email", value=st.session_state["pending_email"], key="otp_email")
                if st.session_state["pending_phone_required"]:
                    c_e, c_p = st.columns(2)
                    e_otp = c_e.text_input("Email verification code", key="e_otp")
                    p_otp = c_p.text_input("Phone verification code", key="p_otp")
                else:
                    e_otp = st.text_input("Email verification code", key="e_otp")
                    p_otp = ""
                verify_col, resend_col = st.columns(2)
                submit_verify = verify_col.form_submit_button("Verify & sign in", type="primary", use_container_width=True)
                submit_resend = resend_col.form_submit_button("Resend codes", use_container_width=True)
            if submit_verify:
                res = api_post("/auth/verify-contact", json={"email": v_email, "email_otp": e_otp, "phone_otp": p_otp})
                if res:
                    st.session_state["auth_token"] = res["access_token"]
                    st.session_state["user"] = res["user"]
                    st.session_state["step_idx"] = 1
                    st.rerun()
            if submit_resend:
                res = api_post("/auth/resend-otp", json={"email": v_email})
                if res:
                    st.success(res["msg"])
                    st.session_state["pending_phone_required"] = bool(res.get("phone_required", True))
                    if not res.get("email_sent") or (res.get("phone_required") and not res.get("sms_sent")):
                        st.warning(res.get("note", "Delivery failed. Check the server's SMTP and Twilio configuration."))

    if st.session_state["auth_token"]:
        me_data = api_get("/auth/me", headers={"Authorization": f"Bearer {st.session_state['auth_token']}"})
        if me_data and me_data.get("kyc_history"):
            st.markdown("#### Previous KYC Submissions")
            st.dataframe(me_data["kyc_history"], use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# STEP 1: Live Webcam / Mobile Browser Anti-Spoofing
# ==============================================================================
elif step == 1:
    st.markdown('<div class="kyc-card">', unsafe_allow_html=True)
    st.subheader("Live Facial Liveness Detection")
    st.caption(
        "Green box = Live Human | Red box = Presentation Attack / Spoof Detected. "
        "Runs locally on CPU using MiniFASNetV2-SE (INT8 ONNX)."
    )

    tab_live, tab_snap = st.tabs(["Real-Time Video Stream (WebRTC)", "Single-Frame Snapshot (Fallback)"])

    with tab_live:
        ctx = webrtc_streamer(
            key="kyc-live-liveness",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
            video_processor_factory=LiveLivenessProcessor,
            media_stream_constraints={"video": {"facingMode": "user"}, "audio": False},
            async_processing=True,
        )
        col_read, col_lock = st.columns(2)
        if ctx.video_processor:
            if col_read.button("Refresh Live Metrics", use_container_width=True):
                latest = ctx.video_processor.get_latest()
                pill = "pill-live" if latest.get("is_live") else "pill-spoof"
                st.markdown(
                    f'<span class="status-pill {pill}">{latest.get("label")}</span> '
                    f'Confidence: **{latest.get("confidence", 0.0):.1%}** | '
                    f'CPU Latency: **{latest.get("inference_ms", 0.0):.1f} ms**',
                    unsafe_allow_html=True,
                )
            if col_lock.button("Verify Liveness on Server", type="primary", use_container_width=True):
                frames = ctx.video_processor.get_frames()
                if len(frames) < 3:
                    st.warning("Not enough frames yet. Look at the camera for a couple of seconds, then try again.")
                else:
                    with st.spinner("Server is analysing your frames..."):
                        res = submit_liveness_frames(frames)
                    if res and res.get("liveness_token"):
                        st.success(f"Server result: {res['message']}")

    with tab_snap:
        pic = st.camera_input("Capture selfie frame from webcam or mobile camera")
        if pic is not None:
            raw_bytes = pic.getvalue()
            res = submit_liveness_frames([raw_bytes])
            if res:
                frame = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                st.image(annotate_frame(frame, res), channels="BGR", caption=res["message"], use_container_width=True)

    if st.session_state["liveness_conf"] is not None and st.session_state.get("liveness_token"):
        conf = st.session_state["liveness_conf"]
        lbl = st.session_state["liveness_label"]
        st.progress(min(max(conf, 0.0), 1.0), text=f"Recorded Liveness Score: {conf:.1%} — {lbl}")
        if st.button("Continue to ID Upload →", type="primary", use_container_width=True):
            st.session_state["step_idx"] = 2
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# STEP 2: Upload & Parse ID Document (EasyOCR)
# ==============================================================================
elif step == 2:
    st.markdown('<div class="kyc-card">', unsafe_allow_html=True)
    st.subheader("Upload Identity Document")
    doc_hint = st.selectbox("Document Type", DOC_TYPES, index=0)
    upload = st.file_uploader(
        "Upload clear photo of Passport, Driver's Licence, Aadhaar, PAN, Voter ID, or Student ID",
        type=["jpg", "jpeg", "png"],
    )

    if upload is not None:
        file_bytes = upload.getvalue()
        st.image(file_bytes, caption="Uploaded ID Document", use_container_width=True)
        if st.button("Extract Identity Credentials (EasyOCR)", type="primary", use_container_width=True):
            with st.spinner("Running local EasyOCR extraction..."):
                res = api_post(
                    "/kyc/ocr",
                    files={"file": (upload.name, file_bytes, upload.type or "image/jpeg")},
                    data={"document_type": doc_hint},
                )
            if res:
                st.session_state["id_fields"] = res["fields"]
                st.session_state["raw_ocr_text"] = res["raw_text"]
                st.session_state["scan_id"] = res["scan_id"]
                st.session_state["id_face_found"] = res["id_face_found"]

    if st.session_state["id_fields"] and st.session_state.get("scan_id"):
        st.markdown("#### Extracted Fields (read-only)")
        fields = st.session_state["id_fields"]
        c1, c2 = st.columns(2)
        c1.text_input("Document Type", value=fields.get("document_type", ""), disabled=True)
        c2.text_input("ID Number", value=fields.get("id_number", ""), disabled=True)
        c1.text_input("Name on ID", value=fields.get("name", ""), disabled=True)
        c2.text_input("Date of Birth", value=fields.get("dob", ""), disabled=True)
        st.caption(
            "Fields are read by the server and cannot be edited, so the audit reflects what is on the card. "
            "If something is wrong, re-upload a sharper, well-lit photo."
        )
        if st.session_state.get("id_face_found") is False:
            st.warning("No face photo was found on the ID, so face matching will be unavailable (manual review).")

        with st.expander("Raw EasyOCR Text"):
            st.text(st.session_state.get("raw_ocr_text", ""))

        if st.button("Continue to SLM Identity Audit →", type="primary", use_container_width=True):
            st.session_state["step_idx"] = 3
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# STEP 3: Local SLM Cross-Verification
# ==============================================================================
elif step == 3:
    st.markdown('<div class="kyc-card">', unsafe_allow_html=True)
    st.subheader("Local SLM Identity Cross-Audit")

    conf = st.session_state.get("liveness_conf")
    fields = st.session_state.get("id_fields", {})

    c1, c2 = st.columns(2)
    c1.metric("Liveness Confidence", f"{conf:.1%}" if conf is not None else "Not captured")
    c2.metric("Parsed ID Number", ("XXXX" + fields["id_number"][-4:]) if fields.get("id_number") else "Missing")

    st.caption(
        f"The name on the ID is compared with your registered account name "
        f"(**{st.session_state['user']['full_name'] if st.session_state.get('user') else '-'}**), "
        "and your live face is compared with the photo on the ID."
    )

    if not st.session_state.get("liveness_token"):
        st.warning("Complete the Live Liveness step first (server-verified).")
    elif not st.session_state.get("scan_id"):
        st.warning("Upload and scan your ID document first.")
    else:
        if st.button("Run Local SLM Compliance Audit", type="primary", use_container_width=True):
            with st.spinner("Cross-validating credentials with local SLM..."):
                verdict = api_post(
                    "/kyc/verify",
                    json={
                        "liveness_token": st.session_state["liveness_token"],
                        "scan_id": st.session_state["scan_id"],
                    },
                )
            if verdict:
                # The evidence handles are single-use and now consumed.
                st.session_state["liveness_token"] = None
                st.session_state["scan_id"] = None
                st.session_state["verdict"] = verdict
                st.session_state["step_idx"] = 4
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# STEP 4: Compliance Verdict, Report Download & Immutable Audit Trail
# ==============================================================================
elif step == 4:
    st.markdown('<div class="kyc-card">', unsafe_allow_html=True)
    st.subheader("Compliance Verdict & Immutable Audit Trail")

    verdict = st.session_state.get("verdict")
    if verdict:
        status_str = verdict["kyc_status"]
        if status_str == "APPROVED":
            st.success(f"KYC Status: **{status_str}** — {verdict['audit_reasoning']}")
        elif status_str == "REJECTED":
            st.error(f"KYC Status: **{status_str}** — {verdict['audit_reasoning']}")
        else:
            st.warning(f"KYC Status: **{status_str}** — {verdict['audit_reasoning']}")

        st.json(
            {
                "kyc_status": verdict["kyc_status"],
                "liveness_confidence": verdict["liveness_confidence"],
                "id_number_parsed": verdict["id_number_parsed"],
                "face_match_score": verdict.get("face_match_score"),
                "document_type": verdict["document_type"],
                "audit_reasoning": verdict["audit_reasoning"],
                "audit_hash": verdict["audit_hash"],
                "slm_engine": verdict["slm_engine"],
            }
        )

        col_d1, col_d2 = st.columns(2)
        report_json = json.dumps(verdict, indent=2)
        col_d1.download_button(
            "Download Compliance Report (JSON)",
            data=report_json,
            file_name=f"kyc_report_{verdict['audit_hash'][:12]}.json",
            mime="application/json",
            use_container_width=True,
        )
        try:
            rep_resp = _http.get(f"{API_BASE}/kyc/report/{verdict['audit_hash']}", headers=auth_headers(), timeout=10)
            if rep_resp.ok:
                col_d2.download_button(
                    "Download Compliance Report (TXT)",
                    data=rep_resp.text,
                    file_name=f"kyc_report_{verdict['audit_hash'][:12]}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        except requests.RequestException:
            pass
    else:
        st.info("Run Step 4 (Identity Audit) to generate a new verdict, or inspect the server audit log below.")

    st.divider()
    audit_data = api_get("/kyc/audit")
    if audit_data:
        chain_ok = audit_data["chain_valid"]
        total = audit_data["total_entries"]
        if chain_ok:
            st.success(f"SHA-256 Hash Chain Verified ({total} immutable records)")
        else:
            st.error("Audit log hash chain integrity check failed!")
        if total > 0:
            raw_jsonl = "\n".join(json.dumps(r) for r in audit_data["entries"]) + "\n"
            st.download_button(
                "Download Full Audit Trail (.jsonl)",
                data=raw_jsonl,
                file_name="kyc_audit_trail.jsonl",
                mime="application/x-ndjson",
            )
            with st.expander(f"Inspect {total} Audit Records"):
                st.json(audit_data["entries"])
    else:
        st.info("Start the FastAPI backend to view and verify the audit trail.")
    st.markdown("</div>", unsafe_allow_html=True)
