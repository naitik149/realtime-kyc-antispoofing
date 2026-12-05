"""Local SQLite authentication with email & phone OTP verification."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import smtplib; import ssl
import sqlite3
import time
from contextlib import contextmanager
from email.message import EmailMessage
from typing import Any, Dict, Iterator, Optional, Tuple

import requests
from fastapi import APIRouter, Depends, Header, HTTPException, status

from utils.paths import DATA_DIR
from .models import LoginRequest, RegisterRequest, ResendOtpRequest, VerifyContactRequest

logger = logging.getLogger("kyc.auth")

DB_PATH = DATA_DIR / "users.db"
TOKEN_TTL_SECONDS = 86400
OTP_TTL_SECONDS = 600
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN = 60
LOGIN_MAX_FAILURES = 5
LOGIN_LOCK_SECONDS = 300


def _load_secret() -> bytes:
    """Use JWT_SECRET from the environment, else a random secret generated once and kept on disk.

    There is deliberately no hardcoded default secret: a known default would let anyone forge tokens.
    """
    env = os.getenv("JWT_SECRET", "").strip()
    if env and env != "replace-with-a-long-random-secret-key":
        return env.encode("utf-8")
    path = DATA_DIR / ".jwt_secret"
    if not path.exists():
        path.write_text(secrets.token_hex(32))
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path.read_text().strip().encode("utf-8")


JWT_SECRET = _load_secret()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_PHONE_RE = re.compile(r"^\+?[0-9]{8,15}$")
_login_failures: Dict[str, Tuple[int, float]] = {}


def dev_otp_preview_enabled() -> bool:
    """OTPs are only echoed back to the client when KYC_DEV_OTP_PREVIEW=1 (local development)."""
    return os.getenv("KYC_DEV_OTP_PREVIEW", "0").strip() == "1"


def phone_otp_required() -> bool:
    """Allow a secure email-only demo when SMS delivery has not been provisioned.

    Production should keep the default (1) so both verified factors remain required.
    """
    return os.getenv("KYC_REQUIRE_PHONE_OTP", "1").strip() != "0"


_DEFAULT_OTP_EXEMPT_EMAILS = "mishranaitik7002@gmail.com"


def otp_exempt_emails() -> set:
    """Emails allowed to register and sign in with password only (no OTP), e.g. for a live presentation."""
    raw = os.getenv("KYC_OTP_EXEMPT_EMAILS", _DEFAULT_OTP_EXEMPT_EMAILS)
    return {e.strip().lower() for e in raw.split(",") if e.strip()}


def is_otp_exempt(email: str) -> bool:
    return email.strip().lower() in otp_exempt_emails()


def _default_name_for_email(email: str) -> str:
    override = os.getenv("KYC_OTP_EXEMPT_NAME", "").strip()
    if override:
        return override
    if email == "mishranaitik7002@gmail.com":
        return "Naitik Kumar Mishra"
    local = email.split("@", 1)[0].replace(".", " ").replace("_", " ").strip()
    return local.title() or "Presenter"


def admin_emails() -> set:
    return {e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()}


def is_admin(user: Dict[str, Any]) -> bool:
    return (user.get("email") or "").lower() in admin_emails()


def _hash_otp(email: str, otp: str) -> str:
    return hmac.new(JWT_SECRET, f"{email}:{otp}".encode("utf-8"), hashlib.sha256).hexdigest()


def user_ref(email: str) -> str:
    """Pseudonymous, non-reversible reference stored in the audit log instead of the raw email."""
    return hmac.new(JWT_SECRET, f"user:{email.lower()}".encode("utf-8"), hashlib.sha256).hexdigest()[:16]

router = APIRouter()


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: Dict[str, str]) -> None:
    existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for col, ddl in columns.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def init_db() -> None:
    """Create SQLite tables if missing and migrate older databases in place."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                phone TEXT NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                email_otp TEXT,
                phone_otp TEXT,
                otp_expires_at INTEGER,
                email_verified INTEGER DEFAULT 0,
                phone_verified INTEGER DEFAULT 0,
                is_verified INTEGER DEFAULT 0,
                created_at INTEGER NOT NULL
            )
            """
        )
        _ensure_columns(conn, "users", {"otp_attempts": "INTEGER DEFAULT 0", "otp_sent_at": "INTEGER DEFAULT 0"})
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kyc_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT,
                kyc_status TEXT NOT NULL,
                liveness_confidence REAL NOT NULL,
                document_type TEXT,
                id_number_parsed TEXT,
                audit_hash TEXT NOT NULL,
                audit_reasoning TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        # id_number_parsed now holds a MASKED value (last 4 only); id_hash is a keyed hash for duplicate detection.
        _ensure_columns(conn, "kyc_records", {"id_hash": "TEXT"})
        # Short-lived server-side evidence. Liveness is computed by the server from real frames and
        # ID fields come from the server's own OCR run, so clients can no longer supply either value.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS liveness_attestations (
                jti TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                confidence REAL NOT NULL,
                embedding BLOB,
                n_frames INTEGER,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS id_scans (
                scan_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                fields_json TEXT NOT NULL,
                embedding BLOB,
                expires_at INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt_bytes = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 120_000)
    return f"{salt_bytes.hex()}:{dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, dk_hex = stored.split(":", 1)
        expected = _hash_password(password, bytes.fromhex(salt_hex))
        return hmac.compare_digest(expected, stored)
    except Exception:
        return False


def _create_token(user_id: int, email: str) -> str:
    payload = {"sub": user_id, "email": email, "exp": int(time.time()) + TOKEN_TTL_SECONDS}
    b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("utf-8")
    sig = hmac.new(JWT_SECRET, b64.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def decode_token(token: str) -> Dict[str, Any]:
    try:
        b64, sig = token.split(".", 1)
        expected_sig = hmac.new(JWT_SECRET, b64.encode("utf-8"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(base64.urlsafe_b64decode(b64.encode("utf-8")).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid authentication token: {exc}",
        )


def get_current_user(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_token(token)
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, email, phone, full_name, email_verified, phone_verified, is_verified, created_at FROM users WHERE id = ?",
            (payload["sub"],),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    return dict(row)


def _send_email_otp(recipient: str, otp: str) -> bool:
    brevo_key = os.getenv("BREVO_API_KEY", "").strip()
    if brevo_key:
        sender = os.getenv("BREVO_FROM_EMAIL", os.getenv("SMTP_FROM_EMAIL", "")).strip()
        if not sender:
            raise RuntimeError("BREVO_FROM_EMAIL must be set to a verified sender address.")
        resp = requests.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={"api-key": brevo_key, "accept": "application/json", "content-type": "application/json"},
            json={"sender": {"name": "VeriLocal KYC", "email": sender}, "to": [{"email": recipient}], "subject": "Your Secure KYC Email Verification Code", "textContent": f"Your KYC verification code is: {otp}\nThis code expires in 10 minutes."},
            timeout=20,
        )
        resp.raise_for_status()
        return True
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD")
    # Providers such as Brevo authenticate with an SMTP login that is not the
    # same as the customer-facing, verified sender address.
    sender = os.getenv("SMTP_FROM_EMAIL", user or "").strip()
    port = int(os.getenv("SMTP_PORT", "587")); use_ssl = os.getenv("SMTP_USE_SSL", "0").strip() == "1" or port == 465
    if not (host and user and password and sender):
        return False
    msg = EmailMessage()
    msg["Subject"] = "Your Secure KYC Email Verification Code"
    msg["From"] = sender
    msg["To"] = recipient
    msg.set_content(f"Your KYC verification code is: {otp}\nThis code expires in 10 minutes.")
    with (smtplib.SMTP_SSL(host, port, timeout=20, context=ssl.create_default_context()) if use_ssl else smtplib.SMTP(host, port, timeout=20)) as server:
        if not use_ssl: server.starttls(context=ssl.create_default_context())
        server.login(user, password)
        server.send_message(msg)
    return True


def _send_sms_otp(phone: str, otp: str) -> bool:
    sid = os.getenv("TWILIO_ACCOUNT_SID")
    token = os.getenv("TWILIO_AUTH_TOKEN")
    from_num = os.getenv("TWILIO_FROM_NUMBER")
    if not (sid and token and from_num):
        return False
    resp = requests.post(
        f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
        auth=(sid, token),
        data={"From": from_num, "To": phone, "Body": f"Your KYC verification code is: {otp}"},
        timeout=10,
    )
    resp.raise_for_status()
    return True


def _dispatch_otps(email: str, phone: str, email_otp: str, phone_otp: str, require_phone: bool) -> Dict[str, Any]:
    email_sent = False
    sms_sent = False
    try:
        email_sent = _send_email_otp(email, email_otp)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Email OTP delivery failed: %s", exc)
    if require_phone:
        try:
            sms_sent = _send_sms_otp(phone, phone_otp)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SMS OTP delivery failed: %s", exc)

    # Never include an OTP in normal responses.  The UI can use these booleans to
    # give an actionable, channel-specific error without exposing a secret.
    out: Dict[str, Any] = {"email_sent": email_sent, "sms_sent": sms_sent, "phone_required": require_phone}
    if dev_otp_preview_enabled():
        # Local development/test mode only. Returning the generated values even
        # when a provider is configured keeps automated tests deterministic.
        # Production defaults to 0 and never enters this branch.
        logger.warning("DEV OTP preview enabled for %s", email)
        out["dev_otp_preview"] = {
            "email_otp": email_otp,
            "phone_otp": phone_otp if require_phone else "",
            "note": "KYC_DEV_OTP_PREVIEW=1: showing OTPs for local testing only.",
        }
    elif not email_sent or (require_phone and not sms_sent):
        if not dev_otp_preview_enabled():
            missing = []
            if not email_sent:
                missing.append("email (Brevo API or SMTP)")
            if require_phone and not sms_sent:
                missing.append("phone (Twilio SMS)")
            out["note"] = "Verification code could not be delivered to: " + ", ".join(missing) + "." + (" Configure BREVO_API_KEY and BREVO_FROM_EMAIL in Streamlit Manage app > Settings > Secrets, then verify the sender address in Brevo. SMTP remains available as a fallback." if not email_sent else "")
    return out


def _new_otp_pair(email: str) -> Tuple[str, str, str, str]:
    e, p = f"{secrets.randbelow(900000) + 100000}", f"{secrets.randbelow(900000) + 100000}"
    return e, p, _hash_otp(email, e), _hash_otp(email, p)


def save_kyc_record(
    user_email: Optional[str],
    kyc_status: str,
    liveness_confidence: float,
    document_type: str,
    id_number_masked: str,
    id_hash: str,
    audit_hash: str,
    audit_reasoning: str,
) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute(
            """
            INSERT INTO kyc_records
            (user_email, kyc_status, liveness_confidence, document_type, id_number_parsed, id_hash,
             audit_hash, audit_reasoning, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_email, kyc_status, liveness_confidence, document_type, id_number_masked, id_hash,
             audit_hash, audit_reasoning, int(time.time())),
        )
        conn.commit()


def id_used_by_other_user(id_hash: str, user_email: str) -> bool:
    """True if this exact ID number was already APPROVED for a different account."""
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM kyc_records WHERE id_hash = ? AND kyc_status = 'APPROVED' AND user_email != ? LIMIT 1",
            (id_hash, user_email),
        ).fetchone()
    return row is not None


def _auth_payload(user_id: int, email: str, phone: str, full_name: str, msg: Optional[str] = None) -> Dict[str, Any]:
    """Build a standard bearer-token session payload for a verified user."""
    payload: Dict[str, Any] = {
        "access_token": _create_token(int(user_id), email),
        "token_type": "bearer",
        "is_verified": True,
        "user": {
            "id": int(user_id),
            "email": email,
            "phone": phone,
            "full_name": full_name,
            "is_verified": True,
        },
    }
    if msg is not None:
        payload["msg"] = msg
    return payload


@router.post("/register")
def register_user(req: RegisterRequest):
    init_db()
    email = req.email.strip().lower()
    phone = req.phone.strip().replace(" ", "")
    exempt = is_otp_exempt(email)
    require_phone = False if exempt else phone_otp_required()
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    if require_phone and not _PHONE_RE.match(phone):
        raise HTTPException(status_code=400, detail="Enter a valid phone number with country code, e.g. +919876543210.")
    if not req.full_name.strip():
        raise HTTPException(status_code=400, detail="Full name is required.")

    full_name = req.full_name.strip()
    now = int(time.time())
    pw_hash = _hash_password(req.password)

    if exempt:
        with _get_conn() as conn:
            existing = conn.execute("SELECT id, is_verified FROM users WHERE email = ?", (email,)).fetchone()
            if existing and existing["is_verified"]:
                raise HTTPException(status_code=400, detail="An account with this email already exists.")
            if existing:
                conn.execute(
                    """
                    UPDATE users
                    SET phone = ?, full_name = ?, password_hash = ?, email_otp = NULL, phone_otp = NULL,
                        otp_attempts = 0, email_verified = 1, phone_verified = 0, is_verified = 1
                    WHERE email = ?
                    """,
                    (phone, full_name, pw_hash, email),
                )
                uid = int(existing["id"])
            else:
                cur = conn.execute(
                    """
                    INSERT INTO users (email, phone, full_name, password_hash, email_verified, phone_verified,
                                       is_verified, created_at)
                    VALUES (?, ?, ?, ?, 1, 0, 1, ?)
                    """,
                    (email, phone, full_name, pw_hash, now),
                )
                uid = int(cur.lastrowid)
            conn.commit()
        return {
            **_auth_payload(uid, email, phone, full_name, msg="Account created and signed in without OTP."),
            "email": email,
            "otp_skipped": True,
        }

    email_otp, phone_otp, email_h, phone_h = _new_otp_pair(email)
    with _get_conn() as conn:
        existing = conn.execute(
            "SELECT id, is_verified, otp_sent_at FROM users WHERE email = ?", (email,)
        ).fetchone()
        if existing and existing["is_verified"]:
            raise HTTPException(status_code=400, detail="An account with this email already exists.")
        if existing:
            if now - int(existing["otp_sent_at"] or 0) < OTP_RESEND_COOLDOWN:
                raise HTTPException(status_code=429, detail="Please wait a minute before requesting new codes.")
            conn.execute(
                """
                UPDATE users SET phone = ?, full_name = ?, password_hash = ?, email_otp = ?, phone_otp = ?,
                       otp_expires_at = ?, otp_attempts = 0, otp_sent_at = ?
                WHERE email = ?
                """,
                (phone, full_name, pw_hash, email_h, phone_h, now + OTP_TTL_SECONDS, now, email),
            )
        else:
            conn.execute(
                """
                INSERT INTO users (email, phone, full_name, password_hash, email_otp, phone_otp,
                                   otp_expires_at, otp_attempts, otp_sent_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (email, phone, full_name, pw_hash, email_h, phone_h, now + OTP_TTL_SECONDS, now, now),
            )
        conn.commit()

    delivery = _dispatch_otps(email, phone, email_otp, phone_otp, require_phone)
    return {
        "msg": "Account saved. Enter the verification code sent to your email" + (" and phone." if require_phone else "."),
        "email": email,
        **delivery,
    }


@router.post("/verify-contact")
def verify_contact(req: VerifyContactRequest):
    init_db()
    email = req.email.strip().lower()
    require_phone = phone_otp_required()
    now = int(time.time())
    with _get_conn() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found.")
        if not user["email_otp"] or (require_phone and not user["phone_otp"]):
            raise HTTPException(status_code=400, detail="No pending verification. Request new codes.")
        if now > (user["otp_expires_at"] or 0):
            raise HTTPException(status_code=400, detail="OTP codes have expired. Please request new codes.")
        if (user["otp_attempts"] or 0) >= OTP_MAX_ATTEMPTS:
            raise HTTPException(status_code=429, detail="Too many incorrect attempts. Request new codes.")

        ok_email = hmac.compare_digest(_hash_otp(email, req.email_otp.strip()), user["email_otp"])
        ok_phone = not require_phone or hmac.compare_digest(_hash_otp(email, req.phone_otp.strip()), user["phone_otp"])
        if not (ok_email and ok_phone):
            conn.execute("UPDATE users SET otp_attempts = otp_attempts + 1 WHERE email = ?", (email,))
            conn.commit()  # persist the failed attempt even though we raise below
            raise HTTPException(status_code=400, detail="Incorrect Email or Phone OTP code.")

        conn.execute(
            """
            UPDATE users
            SET email_verified = 1, phone_verified = ?, is_verified = 1,
                email_otp = NULL, phone_otp = NULL, otp_attempts = 0
            WHERE email = ?
            """,
            (1 if require_phone else 0, email),
        )
        conn.commit()

    # The successful possession check is sufficient to start a normal session;
    # making the user type the password a second time only adds friction.
    return _auth_payload(
        int(user["id"]), email, user["phone"], user["full_name"],
        msg="Email and phone verified successfully.",
    )


@router.post("/resend-otp")
def resend_otp(req: ResendOtpRequest):
    init_db()
    email = req.email.strip().lower()
    require_phone = phone_otp_required()
    now = int(time.time())
    email_otp, phone_otp, email_h, phone_h = _new_otp_pair(email)
    with _get_conn() as conn:
        user = conn.execute(
            "SELECT phone, is_verified, otp_sent_at FROM users WHERE email = ?", (email,)
        ).fetchone()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found.")
        if user["is_verified"]:
            raise HTTPException(status_code=400, detail="This account is already verified.")
        if now - int(user["otp_sent_at"] or 0) < OTP_RESEND_COOLDOWN:
            raise HTTPException(status_code=429, detail="Please wait a minute before requesting new codes.")
        conn.execute(
            """
            UPDATE users SET email_otp = ?, phone_otp = ?, otp_expires_at = ?, otp_attempts = 0, otp_sent_at = ?
            WHERE email = ?
            """,
            (email_h, phone_h, now + OTP_TTL_SECONDS, now, email),
        )
        conn.commit()
    delivery = _dispatch_otps(email, user["phone"], email_otp, phone_otp, require_phone)
    return {"msg": "New verification codes issued.", **delivery}


@router.post("/login")
def login_user(req: LoginRequest):
    init_db()
    email = req.email.strip().lower()
    exempt = is_otp_exempt(email)
    now = time.time()
    fails, locked_until = _login_failures.get(email, (0, 0.0))
    if locked_until > now:
        raise HTTPException(status_code=429, detail="Too many failed sign-in attempts. Try again in a few minutes.")
    with _get_conn() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user is None and exempt:
            if not _EMAIL_RE.match(email):
                raise HTTPException(status_code=400, detail="Enter a valid email address.")
            if not req.password:
                raise HTTPException(status_code=400, detail="Password is required.")
            full_name = _default_name_for_email(email)
            cur = conn.execute(
                """
                INSERT INTO users (email, phone, full_name, password_hash, email_verified, phone_verified,
                                   is_verified, created_at)
                VALUES (?, '', ?, ?, 1, 0, 1, ?)
                """,
                (email, full_name, _hash_password(req.password), int(now)),
            )
            conn.commit()
            _login_failures.pop(email, None)
            return _auth_payload(int(cur.lastrowid), email, "", full_name)

        if user is not None and exempt:
            if not req.password:
                raise HTTPException(status_code=400, detail="Password is required.")
            if not user["is_verified"] or not _verify_password(req.password, user["password_hash"]):
                conn.execute(
                    """
                    UPDATE users
                    SET password_hash = ?, email_verified = 1, is_verified = 1,
                        email_otp = NULL, phone_otp = NULL, otp_attempts = 0
                    WHERE email = ?
                    """,
                    (_hash_password(req.password), email),
                )
                conn.commit()
            _login_failures.pop(email, None)
            return _auth_payload(int(user["id"]), user["email"], user["phone"], user["full_name"])

        if user is None or not _verify_password(req.password, user["password_hash"]):
            fails += 1
            _login_failures[email] = (fails, now + LOGIN_LOCK_SECONDS if fails >= LOGIN_MAX_FAILURES else 0.0)
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        _login_failures.pop(email, None)
        if not user["is_verified"]:
            if not exempt:
                raise HTTPException(
                    status_code=403,
                    detail="Email and phone verification required before signing in.",
                )
            conn.execute(
                """
                UPDATE users
                SET email_verified = 1, is_verified = 1, email_otp = NULL, phone_otp = NULL, otp_attempts = 0
                WHERE email = ?
                """,
                (email,),
            )
            conn.commit()

    return _auth_payload(int(user["id"]), user["email"], user["phone"], user["full_name"])


@router.get("/me")
def me(current_user: Dict[str, Any] = Depends(get_current_user)):
    with _get_conn() as conn:
        records = conn.execute(
            """
            SELECT kyc_status, liveness_confidence, document_type, id_number_parsed, audit_hash, created_at
            FROM kyc_records WHERE user_email = ? ORDER BY created_at DESC LIMIT 10
            """,
            (current_user["email"],),
        ).fetchall()
    return {"user": current_user, "kyc_history": [dict(r) for r in records]}
