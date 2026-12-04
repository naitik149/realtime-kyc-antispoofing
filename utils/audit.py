"""Immutable SHA-256 hash-chained JSONL audit log."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .paths import DATA_DIR

AUDIT_FILE = DATA_DIR / "audit.log"
_audit_lock = threading.Lock()


def _compute_chain_hash(prev_hash: str, timestamp: int, entry: Dict[str, Any]) -> str:
    payload = json.dumps(
        {"prev_hash": prev_hash, "timestamp": timestamp, "entry": entry},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_audit_entry(entry: Dict[str, Any]) -> str:
    """Append a tamper-evident JSON-L record chained via SHA-256 to the previous entry."""
    with _audit_lock:
        prev_hash = "0" * 64
        if AUDIT_FILE.exists() and AUDIT_FILE.stat().st_size > 0:
            with AUDIT_FILE.open("r", encoding="utf-8") as f:
                lines = [ln.strip() for ln in f if ln.strip()]
            if lines:
                try:
                    prev_hash = json.loads(lines[-1]).get("hash", prev_hash)
                except json.JSONDecodeError:
                    pass

        ts = int(time.time())
        entry_hash = _compute_chain_hash(prev_hash, ts, entry)
        record = {
            "prev_hash": prev_hash,
            "hash": entry_hash,
            "timestamp": ts,
            "entry": entry,
        }
        with AUDIT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return entry_hash


def read_audit_entries() -> List[Dict[str, Any]]:
    """Read all recorded audit entries from disk."""
    if not AUDIT_FILE.exists():
        return []
    records: List[Dict[str, Any]] = []
    with AUDIT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def find_audit_entry(audit_hash: str) -> Optional[Dict[str, Any]]:
    """Find a single audit record by its SHA-256 hash."""
    for rec in read_audit_entries():
        if rec.get("hash") == audit_hash:
            return rec
    return None


def verify_audit_chain() -> Tuple[bool, int]:
    """Verify the cryptographic integrity of the entire audit log."""
    records = read_audit_entries()
    expected_prev = "0" * 64
    for rec in records:
        if rec.get("prev_hash") != expected_prev:
            return False, len(records)
        expected_hash = _compute_chain_hash(
            rec["prev_hash"], rec["timestamp"], rec["entry"]
        )
        if rec.get("hash") != expected_hash:
            return False, len(records)
        expected_prev = expected_hash
    return True, len(records)
