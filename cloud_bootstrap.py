"""Start the local API when this app runs on Streamlit Community Cloud."""
import importlib
import os
import socket
import sys
import threading
import time

import requests
import streamlit as st

_SECRET_KEYS = (
    "JWT_SECRET", "ADMIN_EMAILS", "SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME",
    "SMTP_PASSWORD", "SMTP_FROM_EMAIL", "SMTP_USE_SSL", "BREVO_API_KEY", "BREVO_FROM_EMAIL",
    "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM_NUMBER", "TWILIO_VERIFY_SERVICE_SID",
    "KYC_REQUIRE_PHONE_OTP", "KYC_DEV_OTP_PREVIEW", "KYC_OTP_EXEMPT_EMAILS", "KYC_OTP_EXEMPT_NAME",
    "KYC_PRESENTER_EMAIL", "KYC_EMBED_API", "KYC_API_URL", "KYC_API_HOST", "OLLAMA_BASE_URL",
)


def _load_streamlit_secrets():
    for key in _SECRET_KEYS:
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            os.environ.setdefault(key, str(value))
    # Free demo mode uses email verification; phone OTP needs a separately
    # provisioned SMS service and can be enabled explicitly with a secret.
    os.environ.setdefault("KYC_REQUIRE_PHONE_OTP", "0")


def _pick_api_port() -> int:
    preferred = int(os.getenv("KYC_API_PORT", "8000"))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _reload_backend_modules() -> None:
    for mod_name in (
        "backend.app.models",
        "backend.app.auth",
        "backend.app.kycstore",
        "backend.app.kyc",
        "backend.app.main",
    ):
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])


@st.cache_resource(show_spinner=False)
def ensure_embedded_api(build_tag: str = "presentation-no-login-v3"):
    _ = build_tag
    _load_streamlit_secrets()
    if os.getenv("KYC_EMBED_API", "1").strip() != "1":
        return None
    if os.getenv("KYC_API_URL", "").strip():
        return None

    import uvicorn

    _reload_backend_modules()
    port = _pick_api_port()
    server = uvicorn.Server(uvicorn.Config(
        "backend.app.main:app", host="127.0.0.1", port=port,
        log_level="warning", access_log=False,
    ))
    thread = threading.Thread(target=server.run, daemon=True, name=f"kyc-api-{port}")
    thread.start()

    session = requests.Session()
    session.trust_env = False
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if session.get(f"http://127.0.0.1:{port}/health", timeout=0.5).ok:
                return f"http://127.0.0.1:{port}"
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError("The local KYC API did not start. Check the app logs.")
