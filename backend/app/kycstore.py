"""Short-lived server-side KYC evidence (liveness attestations and ID scans).

Why this exists: the client used to send `liveness_confidence` and the ID fields straight to
/kyc/verify, so anyone could POST `0.99` or edit the OCR text. Now the server computes both from the
real images, keeps them here for a few minutes, and /kyc/verify only receives opaque handles.
Evidence is single-use and deleted after verification, so raw ID numbers / DOBs / face embeddings do not
linger in the database.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException

from . import auth

LIVENESS_TTL = 600  # seconds
SCAN_TTL = 1800


def _purge_expired(conn) -> None:
    now = int(time.time())
    conn.execute("DELETE FROM liveness_attestations WHERE expires_at < ?", (now,))
    conn.execute("DELETE FROM id_scans WHERE expires_at < ?", (now,))


def create_attestation(user_id: int, confidence: float, embedding: Optional[bytes], n_frames: int) -> str:
    jti = secrets.token_urlsafe(24)
    now = int(time.time())
    with auth._get_conn() as conn:
        _purge_expired(conn)
        conn.execute(
            "INSERT INTO liveness_attestations (jti, user_id, confidence, embedding, n_frames, expires_at, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (jti, user_id, float(confidence), embedding, n_frames, now + LIVENESS_TTL, now),
        )
        conn.commit()
    return jti


def create_scan(user_id: int, fields: Dict[str, str], embedding: Optional[bytes]) -> str:
    scan_id = secrets.token_urlsafe(24)
    now = int(time.time())
    with auth._get_conn() as conn:
        _purge_expired(conn)
        conn.execute(
            "INSERT INTO id_scans (scan_id, user_id, fields_json, embedding, expires_at, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (scan_id, user_id, json.dumps(fields), embedding, now + SCAN_TTL, now),
        )
        conn.commit()
    return scan_id


def consume_evidence(user_id: int, liveness_token: str, scan_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch and delete (single use) the caller's own liveness attestation and ID scan."""
    now = int(time.time())
    with auth._get_conn() as conn:
        att = conn.execute(
            "SELECT * FROM liveness_attestations WHERE jti = ? AND user_id = ? AND expires_at >= ?",
            (liveness_token, user_id, now),
        ).fetchone()
        scan = conn.execute(
            "SELECT * FROM id_scans WHERE scan_id = ? AND user_id = ? AND expires_at >= ?",
            (scan_id, user_id, now),
        ).fetchone()
        if att is None:
            raise HTTPException(status_code=400, detail="Liveness evidence missing, expired or already used. Redo the live check.")
        if scan is None:
            raise HTTPException(status_code=400, detail="ID scan missing, expired or already used. Re-upload the ID.")
        conn.execute("DELETE FROM liveness_attestations WHERE jti = ?", (liveness_token,))
        conn.execute("DELETE FROM id_scans WHERE scan_id = ?", (scan_id,))
        conn.commit()
    att_d, scan_d = dict(att), dict(scan)
    scan_d["fields"] = json.loads(scan_d.pop("fields_json"))
    return att_d, scan_d
