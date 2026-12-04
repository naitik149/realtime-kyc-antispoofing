"""Start the local API when this app runs on Streamlit Community Cloud."""
import os
import threading
import time

import requests
import streamlit as st

_SECRET_KEYS = (
    "JWT_SECRET", "ADMIN_EMAILS", "SMTP_HOST", "SMTP_PORT", "SMTP_USERNAME",
    "SMTP_PASSWORD", "SMTP_FROM_EMAIL", "SMTP_USE_SSL", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
    "TWILIO_VERIFY_SERVICE_SID", "KYC_REQUIRE_PHONE_OTP", "KYC_DEV_OTP_PREVIEW",
    "KYC_EMBED_API", "KYC_API_URL", "KYC_API_HOST", "OLLAMA_BASE_URL",
)


def _load_streamlit_secrets():
    for key in _SECRET_KEYS:
        try:
            value = st.secrets.get(key)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            os.environ.setdefault(key, str(value))


@st.cache_resource(show_spinner=False)
def ensure_embedded_api():
    _load_streamlit_secrets()
    if os.getenv("KYC_EMBED_API", "1").strip() != "1":
        return None
    if os.getenv("KYC_API_URL", "").strip():
        return None

    import uvicorn

    port = int(os.getenv("KYC_API_PORT", "8000"))
    server = uvicorn.Server(uvicorn.Config(
        "backend.app.main:app", host="127.0.0.1", port=port,
        log_level="warning", access_log=False,
    ))
    thread = threading.Thread(target=server.run, daemon=True, name="kyc-api")
    thread.start()

    session = requests.Session()
    session.trust_env = False
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if session.get(f"http://127.0.0.1:{port}/health", timeout=0.5).ok:
                return thread
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError("The local KYC API did not start. Check the app logs.")
