"""End-to-end tests against a live local Uvicorn/FastAPI server (temp DB + temp audit log).

Optional: set KYC_TEST_FACE_IMAGE=/path/to/face.jpg to also run the real liveness + face-embedding test.
"""

import os
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import requests
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ["KYC_DEV_OTP_PREVIEW"] = "1"  # tests need to read OTPs; production default is OFF
os.environ["OLLAMA_URL"] = "http://127.0.0.1:9"  # force the deterministic fallback (no SLM in CI)

from backend.app import auth as auth_mod
from backend.app import kyc as kyc_mod
from backend.app import kycstore
from backend.app.main import app
from utils import audit as audit_mod
from utils.face_match import emb_to_bytes
from utils.ocr import mask_id_number, parse_id_text, validate_id_number, verhoeff_valid

PAN_OK = {"document_type": "PAN Card", "name": "Alice Sharma", "dob": "14/08/1998", "id_number": "ABCPE1234F"}
EMB_A = np.ones(128, dtype=np.float32)
EMB_OPPOSITE = np.tile(np.array([1, -1], dtype=np.float32), 64)  # cosine 0 vs EMB_A


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class KycAppTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        tmp_path = Path(cls.tmp_dir.name)
        auth_mod.DB_PATH = tmp_path / "test_users.db"
        audit_mod.AUDIT_FILE = tmp_path / "test_audit.log"
        auth_mod.init_db()

        cls.http = requests.Session()
        cls.http.trust_env = False
        cls.port = _find_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning"))
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                if cls.http.get(f"{cls.base_url}/health", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.http.close()
        cls.server.should_exit = True
        cls.thread.join(timeout=5)
        cls.tmp_dir.cleanup()

    # ---- helpers ---------------------------------------------------------
    def post(self, path, token=None, **kw):
        h = {"Authorization": f"Bearer {token}"} if token else {}
        return self.http.post(f"{self.base_url}{path}", headers=h, timeout=10, **kw)

    def get(self, path, token=None):
        h = {"Authorization": f"Bearer {token}"} if token else {}
        return self.http.get(f"{self.base_url}{path}", headers=h, timeout=10)

    def make_user(self, email, name):
        reg = self.post("/auth/register", json={"email": email, "phone": "+919876543210",
                                                "full_name": name, "password": "StrongPassword123"})
        self.assertEqual(reg.status_code, 200, reg.text)
        o = reg.json()["dev_otp_preview"]
        ver = self.post("/auth/verify-contact", json={"email": email, "email_otp": o["email_otp"],
                                                       "phone_otp": o["phone_otp"]})
        self.assertEqual(ver.status_code, 200, ver.text)
        login = self.post("/auth/login", json={"email": email, "password": "StrongPassword123"})
        self.assertEqual(login.status_code, 200, login.text)
        j = login.json()
        return j["access_token"], j["user"]["id"]

    def verify_with(self, token, user_id, conf=0.97, fields=None, emb_live=EMB_A, emb_id=EMB_A):
        jti = kycstore.create_attestation(user_id, conf, emb_to_bytes(emb_live) if emb_live is not None else None, 3)
        scan = kycstore.create_scan(user_id, dict(fields or PAN_OK), emb_to_bytes(emb_id) if emb_id is not None else None)
        return self.post("/kyc/verify", token, json={"liveness_token": jti, "scan_id": scan})

    # ---- tests -----------------------------------------------------------
    def test_01_health(self):
        self.assertEqual(self.get("/health").json(), {"status": "ok"})

    def test_02_otp_flow_and_hardening(self):
        # Preview ON (test mode): OTPs returned; stored only as hashes.
        token, uid = self.make_user("alice@example.com", "Alice Sharma")
        with sqlite3.connect(auth_mod.DB_PATH) as c:
            row = c.execute("SELECT email_otp, phone_otp FROM users WHERE email='alice@example.com'").fetchone()
        self.assertEqual(row, (None, None))  # cleared after successful verification

        # Preview OFF (production default): OTPs must NOT appear in the HTTP response.
        os.environ["KYC_DEV_OTP_PREVIEW"] = "0"
        try:
            reg = self.post("/auth/register", json={"email": "bob@example.com", "phone": "+919876500000",
                                                    "full_name": "Bob Rao", "password": "StrongPassword123"})
            self.assertEqual(reg.status_code, 200)
            self.assertNotIn("dev_otp_preview", reg.json())
            with sqlite3.connect(auth_mod.DB_PATH) as c:
                eo, po = c.execute("SELECT email_otp, phone_otp FROM users WHERE email='bob@example.com'").fetchone()
            self.assertGreater(len(eo), 30)  # a hash, not a 6-digit code
            self.assertFalse(eo.isdigit())
            # Brute-force protection: 5 wrong guesses then locked, even for the right code afterwards.
            for _ in range(5):
                r = self.post("/auth/verify-contact", json={"email": "bob@example.com", "email_otp": "000000", "phone_otp": "000000"})
                self.assertEqual(r.status_code, 400)
            r = self.post("/auth/verify-contact", json={"email": "bob@example.com", "email_otp": "000000", "phone_otp": "000000"})
            self.assertEqual(r.status_code, 429)
            # Resend cooldown
            self.assertEqual(self.post("/auth/resend-otp", json={"email": "bob@example.com"}).status_code, 429)
        finally:
            os.environ["KYC_DEV_OTP_PREVIEW"] = "1"
        # Unverified accounts cannot sign in
        self.assertEqual(self.post("/auth/login", json={"email": "bob@example.com", "password": "StrongPassword123"}).status_code, 403)
        self.assertEqual(self.get("/auth/me", token).json()["user"]["full_name"], "Alice Sharma")

        # Presentation mode can use a real email OTP without requiring an SMS provider or phone number.
        os.environ["KYC_REQUIRE_PHONE_OTP"] = "0"
        try:
            reg = self.post("/auth/register", json={"email": "email-only@example.com", "full_name": "Email Only",
                                                     "password": "StrongPassword123"})
            self.assertEqual(reg.status_code, 200, reg.text)
            self.assertFalse(reg.json()["phone_required"])
            preview = reg.json()["dev_otp_preview"]
            ver = self.post("/auth/verify-contact", json={"email": "email-only@example.com",
                                                            "email_otp": preview["email_otp"]})
            self.assertEqual(ver.status_code, 200, ver.text)
            self.assertTrue(ver.json()["access_token"])
        finally:
            os.environ["KYC_REQUIRE_PHONE_OTP"] = "0"

    def test_03_kyc_endpoints_require_auth(self):
        for method, path in [("post", "/kyc/verify"), ("post", "/kyc/ocr"), ("post", "/kyc/liveness"),
                             ("get", "/kyc/audit"), ("get", "/kyc/audit/download"), ("get", "/kyc/report/abc")]:
            r = getattr(self.http, method)(f"{self.base_url}{path}", timeout=5)
            self.assertEqual(r.status_code, 401, f"{path} should require a token")

    def test_04_parsers_and_validators(self):
        pan = parse_id_text(["INCOME TAX DEPARTMENT", "ALICE SHARMA", "DOB: 14/08/1998", "ABCPE1234F"])
        self.assertEqual((pan["document_type"], pan["id_number"], pan["dob"], pan["name"]),
                         ("PAN Card", "ABCPE1234F", "14/08/1998", "Alice Sharma"))
        # A user-chosen hint must not override what the document clearly is.
        hinted = parse_id_text(["INCOME TAX DEPARTMENT", "ALICE SHARMA", "ABCPE1234F"], hint_doc_type="Student ID")
        self.assertEqual(hinted["document_type"], "PAN Card")
        # Aadhaar: structure passes the parser; checksum is enforced by the validator.
        a = parse_id_text(["Unique Identification Authority of India", "Rohan Verma", "DOB: 02/05/1995", "1234 5678 9012"])
        self.assertEqual(a["document_type"], "Aadhaar Card")
        base = "23456789012"
        good = next(base + str(d) for d in range(10) if verhoeff_valid(base + str(d)))
        bad = good[:-1] + str((int(good[-1]) + 1) % 10)
        self.assertTrue(validate_id_number("Aadhaar Card", good)[0])
        self.assertFalse(validate_id_number("Aadhaar Card", bad)[0])
        self.assertFalse(validate_id_number("PAN Card", "ABCDE1234F")[0])  # 4th letter must be a holder type
        self.assertTrue(validate_id_number("PAN Card", "ABCPE1234F")[0])
        self.assertEqual(mask_id_number("1234 5678 9012"), "XXXXXXXX9012")

    def test_05_name_matching_is_strict(self):
        nm = kyc_mod.names_match
        self.assertTrue(nm("Alice Sharma", "ALICE SHARMA"))
        self.assertTrue(nm("Alice Sharma", "Alice K Sharma"))
        self.assertTrue(nm("Alice Sharma", "Alise Sharma"))      # 1-letter OCR error tolerated
        self.assertFalse(nm("Alice Sharma", "Rohan Sharma"))      # one shared word is NOT enough
        self.assertFalse(nm("Alice Sharma", "Priya Nair"))
        self.assertIsNone(nm("Alice Sharma", ""))

    def test_06_liveness_real_image_optional(self):
        img = os.getenv("KYC_TEST_FACE_IMAGE")
        if not img or not Path(img).exists():
            self.skipTest("Set KYC_TEST_FACE_IMAGE to a face photo to run this test")
        token, _ = self.make_user("carol@example.com", "Carol Dsouza")
        with open(img, "rb") as f:
            r = self.post("/kyc/liveness", token, files=[("files", ("f.jpg", f.read(), "image/jpeg"))])
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertTrue(d["face_detected"])
        self.assertIsNotNone(d["liveness_token"])

    def test_07_client_can_no_longer_forge_liveness_or_fields(self):
        token, uid = self.make_user("dave@example.com", "Dave Singh")
        forged = self.post("/kyc/verify", token, json={"liveness_confidence": 0.99, "id_fields": PAN_OK})
        self.assertEqual(forged.status_code, 422)  # old payload shape is rejected
        fake = self.post("/kyc/verify", token, json={"liveness_token": "made-up", "scan_id": "made-up"})
        self.assertEqual(fake.status_code, 400)

    def test_08_verdict_rules(self):
        token, uid = self.make_user("erin@example.com", "Alice Sharma")
        ok = self.verify_with(token, uid)
        self.assertEqual(ok.status_code, 200, ok.text)
        v = ok.json()
        self.assertEqual(v["kyc_status"], "APPROVED")
        self.assertEqual(v["id_number_parsed"], "XXXXXX234F")        # masked
        self.assertEqual(v["dob_parsed"], "1998")                      # year only
        self.assertAlmostEqual(v["face_match_score"], 1.0, places=3)

        cases = [
            ("spoof", dict(conf=0.35), "REJECTED"),
            ("different face", dict(emb_id=EMB_OPPOSITE), "REJECTED"),
            ("no face on ID", dict(emb_id=None), "MANUAL_REVIEW"),
            ("name mismatch", dict(fields={**PAN_OK, "name": "Rohan Sharma"}), "MANUAL_REVIEW"),
            ("bad id number", dict(fields={**PAN_OK, "id_number": "ABCDE1234F"}), "MANUAL_REVIEW"),
            ("minor", dict(fields={**PAN_OK, "dob": "14/08/2015"}), "REJECTED"),
            ("no dob", dict(fields={**PAN_OK, "dob": ""}), "MANUAL_REVIEW"),
        ]
        for label, kw, expected in cases:
            r = self.verify_with(token, uid, **kw)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["kyc_status"], expected, label)

    def test_09_evidence_is_single_use_and_user_bound(self):
        t1, u1 = self.make_user("frank@example.com", "Alice Sharma")
        t2, u2 = self.make_user("gina@example.com", "Alice Sharma")
        jti = kycstore.create_attestation(u1, 0.97, emb_to_bytes(EMB_A), 3)
        scan = kycstore.create_scan(u1, dict(PAN_OK), emb_to_bytes(EMB_A))
        stolen = self.post("/kyc/verify", t2, json={"liveness_token": jti, "scan_id": scan})
        self.assertEqual(stolen.status_code, 400)                      # other users can't use it
        self.assertEqual(self.post("/kyc/verify", t1, json={"liveness_token": jti, "scan_id": scan}).status_code, 200)
        self.assertEqual(self.post("/kyc/verify", t1, json={"liveness_token": jti, "scan_id": scan}).status_code, 400)  # replay
        with sqlite3.connect(auth_mod.DB_PATH) as c:                   # raw evidence deleted after use
            self.assertEqual(c.execute("SELECT COUNT(*) FROM id_scans WHERE user_id=?", (u1,)).fetchone()[0], 0)

    def test_10_duplicate_id_across_accounts_goes_to_review(self):
        t1, u1 = self.make_user("hank@example.com", "Alice Sharma")
        t2, u2 = self.make_user("ivy@example.com", "Alice Sharma")
        self.assertEqual(self.verify_with(t1, u1, fields={**PAN_OK, "id_number": "ZZZPA9999Z"}).json()["kyc_status"], "APPROVED")
        second = self.verify_with(t2, u2, fields={**PAN_OK, "id_number": "ZZZPA9999Z"}).json()
        self.assertEqual(second["kyc_status"], "MANUAL_REVIEW")
        self.assertIn("different account", second["audit_reasoning"])

    def test_11_audit_isolation_masking_and_chain(self):
        t1, u1 = self.make_user("jack@example.com", "Alice Sharma")
        t2, u2 = self.make_user("kate@example.com", "Alice Sharma")
        h1 = self.verify_with(t1, u1, fields={**PAN_OK, "id_number": "QWEPA1111Q"}).json()["audit_hash"]
        self.verify_with(t2, u2, fields={**PAN_OK, "id_number": "QWEPA2222Q"})

        a1 = self.get("/kyc/audit", t1).json()
        self.assertTrue(a1["chain_valid"])
        self.assertTrue(all("QWEPA2222Q" not in str(e) for e in a1["entries"]))
        self.assertEqual(self.get(f"/kyc/report/{h1}", t1).status_code, 200)
        self.assertEqual(self.get(f"/kyc/report/{h1}", t2).status_code, 404)  # someone else's report

        report = self.get(f"/kyc/report/{h1}", t1).text
        self.assertIn("XXXXXX111Q", report)
        raw_log = audit_mod.AUDIT_FILE.read_text()
        for secret in ("QWEPA1111Q", "QWEPA2222Q", "14/08/1998", "jack@example.com"):
            self.assertNotIn(secret, raw_log)                          # no raw ID, full DOB or email on disk

    def test_12_otp_exempt_presenter_signin_and_register(self):
        # Direct Sign In with presenter email works immediately without prior registration or OTP
        first_login = self.post("/auth/login", json={"email": "mishranaitik7002@gmail.com", "password": "MyDemoPassword"})
        self.assertEqual(first_login.status_code, 200, first_login.text)
        j = first_login.json()
        self.assertTrue(j["access_token"])
        self.assertTrue(j["user"]["is_verified"])
        self.assertEqual(j["user"]["full_name"], "Naitik Kumar Mishra")

        # Subsequent Sign In with exempt email succeeds with any non-empty password (and requires a password)
        self.assertEqual(
            self.post("/auth/login", json={"email": "mishranaitik7002@gmail.com", "password": ""}).status_code,
            400,
        )
        self.assertEqual(
            self.post("/auth/login", json={"email": "mishranaitik7002@gmail.com", "password": "MyDemoPassword"}).status_code,
            200,
        )

        # Registering an exempt email also skips OTP and returns an access token immediately
        prev = os.environ.get("KYC_OTP_EXEMPT_EMAILS")
        os.environ["KYC_OTP_EXEMPT_EMAILS"] = "mishranaitik7002@gmail.com,presenter@example.com"
        try:
            reg = self.post("/auth/register", json={
                "email": "presenter@example.com",
                "full_name": "Presenter Demo",
                "password": "StrongPassword123",
            })
            self.assertEqual(reg.status_code, 200, reg.text)
            self.assertTrue(reg.json()["otp_skipped"])
            self.assertTrue(reg.json()["access_token"])
        finally:
            if prev is None:
                os.environ.pop("KYC_OTP_EXEMPT_EMAILS", None)
            else:
                os.environ["KYC_OTP_EXEMPT_EMAILS"] = prev


if __name__ == "__main__":
    unittest.main(verbosity=2)
