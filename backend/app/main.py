"""FastAPI entry point for Real-Time Video KYC Anti-Spoofing & Identity Audit Engine."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_env_file(env_path: Path) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path)
        return
    except ImportError:
        pass
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

_load_env_file(PROJECT_ROOT / ".env")

from .auth import init_db, router as auth_router
from .kyc import router as kyc_router, start_slm_warmup

app = FastAPI(title="KYC Anti-Spoofing & Identity Audit API", version="1.0.0")

# Bearer tokens (not cookies) are used, so credentials are not needed. Restrict origins via CORS_ORIGINS.
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    start_slm_warmup()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


app.include_router(auth_router, prefix="/auth", tags=["auth"])
app.include_router(kyc_router, prefix="/kyc", tags=["kyc"])
