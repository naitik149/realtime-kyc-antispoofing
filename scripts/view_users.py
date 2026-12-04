#!/usr/bin/env python3
"""Admin tool: list registered users (name, email, phone) straight from the local SQLite database.

Usage:
    python scripts/view_users.py                      # table of all users
    python scripts/view_users.py --csv users.csv      # also export to CSV
    python scripts/view_users.py --kyc                # show KYC outcomes (IDs are masked)
    python scripts/view_users.py --db path/to/users.db

Password hashes and OTP hashes are never shown. This is personal data: keep exports private and delete
them when done.
"""
import argparse
import csv
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "users.db"


def ts(v):
    return datetime.fromtimestamp(v, timezone.utc).strftime("%Y-%m-%d %H:%M") if v else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--csv", help="export users to this CSV file")
    ap.add_argument("--kyc", action="store_true", help="show KYC records instead of users")
    a = ap.parse_args()
    if not Path(a.db).exists():
        sys.exit(f"Database not found: {a.db}")
    conn = sqlite3.connect(a.db)
    conn.row_factory = sqlite3.Row

    if a.kyc:
        rows = conn.execute(
            "SELECT user_email, kyc_status, document_type, id_number_parsed, liveness_confidence, created_at "
            "FROM kyc_records ORDER BY created_at DESC"
        ).fetchall()
        print(f"{'EMAIL':32} {'STATUS':14} {'DOCUMENT':16} {'ID (masked)':14} {'LIVE':>5}  CREATED (UTC)")
        for r in rows:
            print(f"{(r['user_email'] or ''):32} {r['kyc_status']:14} {(r['document_type'] or ''):16} "
                  f"{(r['id_number_parsed'] or ''):14} {r['liveness_confidence']:>5.2f}  {ts(r['created_at'])}")
        print(f"\n{len(rows)} KYC record(s)")
        return

    rows = conn.execute(
        "SELECT id, full_name, email, phone, email_verified, phone_verified, is_verified, created_at "
        "FROM users ORDER BY created_at DESC"
    ).fetchall()
    print(f"{'ID':>3}  {'NAME':22} {'EMAIL':30} {'PHONE':16} VERIFIED  CREATED (UTC)")
    for r in rows:
        v = "yes" if r["is_verified"] else "no"
        print(f"{r['id']:>3}  {r['full_name'][:22]:22} {r['email'][:30]:30} {r['phone']:16} {v:8}  {ts(r['created_at'])}")
    print(f"\n{len(rows)} user(s), {sum(1 for r in rows if r['is_verified'])} verified")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "full_name", "email", "phone", "email_verified", "phone_verified", "is_verified", "created_at_utc"])
            for r in rows:
                w.writerow([r["id"], r["full_name"], r["email"], r["phone"], r["email_verified"],
                            r["phone_verified"], r["is_verified"], ts(r["created_at"])])
        print(f"Exported to {a.csv}")


if __name__ == "__main__":
    main()
