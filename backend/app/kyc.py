"""KYC endpoints: MiniFASNet ONNX liveness, EasyOCR ID parsing, SFace face match, Ollama SLM audit, reports.

Security model (all endpoints require a signed-in, OTP-verified user):
  * Liveness is computed HERE from uploaded frames; the client cannot submit a score.
  * ID fields come from HERE (server OCR); the client cannot edit them.
  * /verify takes only opaque single-use handles to that evidence.
  * The SLM writes the explanation and may only *downgrade* APPROVED to MANUAL_REVIEW; it never
    supplies facts (ID number, name, DOB) and can never upgrade a verdict.
  * Audit log / reports store masked ID numbers and birth YEAR only, plus a pseudonymous user reference.
"""

from __future__ import annotations

import hmac
import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse, Response

from utils import audit as audit_mod
from utils.face_match import (
    DEFAULT_MATCH_THRESHOLD,
    cosine_score,
    emb_from_bytes,
    emb_to_bytes,
    embed_largest_face,
    mean_embedding,
)
from utils.liveness import DEFAULT_LIVENESS_THRESHOLD, analyze_frame
from utils.ocr import extract_id_fields, mask_id_number, normalize_id_number, validate_id_number
from . import auth, kycstore
from .auth import get_current_user, is_admin, user_ref
from .models import LivenessResult, OcrResult, VerificationResult, VerifyPayload

router = APIRouter()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "90"))
PREFERRED_OLLAMA_MODELS = ("qwen2.5:1.5b", "phi3:mini", "phi3", "qwen2.5:3b", "llama3.2:1b")
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", DEFAULT_MATCH_THRESHOLD))
FACE_REJECT_BELOW = 0.20  # clearly a different person
MIN_AGE = 18
MAX_FRAMES = 8
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

_local_http = requests.Session()
_local_http.trust_env = False


# ----------------------------------------------------------------------------
# Deterministic checks
# ----------------------------------------------------------------------------
def _parse_dob(dob_str: str) -> Optional[datetime]:
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(dob_str.strip(), fmt)
        except ValueError:
            continue
    return None


def _age_from_dob(dob_raw: str) -> Tuple[Optional[int], Optional[int]]:
    """Return (age_years, birth_year). Handles full dates and year-only (Aadhaar 'Year of Birth')."""
    dob_raw = (dob_raw or "").strip()
    today = datetime.now(timezone.utc).date()
    dt = _parse_dob(dob_raw)
    if dt:
        age = today.year - dt.year - ((today.month, today.day) < (dt.month, dt.day))
        return age, dt.year
    if re.fullmatch(r"(?:19|20)\d{2}", dob_raw):
        year = int(dob_raw)
        return today.year - year, year
    return None, None


def _tokens(name: str) -> List[str]:
    return re.findall(r"[a-z]+", (name or "").lower())


def names_match(registered: str, id_name: str) -> Optional[bool]:
    """Strict-but-OCR-tolerant name comparison. Every token of the shorter name must match a distinct
    token of the longer one (fuzzy ratio >= 0.8, or an initial). One shared word is NOT enough."""
    a, b = _tokens(registered), _tokens(id_name)
    if not a or not b:
        return None
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    used: set = set()
    matched = 0
    for t in short:
        best_i, best_r = -1, 0.0
        for i, u in enumerate(long_):
            if i in used:
                continue
            if len(t) == 1:
                r = 1.0 if u.startswith(t) else 0.0
            elif len(u) == 1:
                r = 1.0 if t.startswith(u) else 0.0
            else:
                r = SequenceMatcher(None, t, u).ratio()
            if r > best_r:
                best_i, best_r = i, r
        if best_r >= 0.8:
            matched += 1
            used.add(best_i)
    return matched == len(short) and (len(short) >= 2 or len(long_) == 1)


def _id_hash(id_number: str) -> str:
    return hmac.new(auth.JWT_SECRET, f"id:{normalize_id_number(id_number)}".encode(), hashlib.sha256).hexdigest()


def _run_checks(
    liveness_conf: float,
    fields: Dict[str, str],
    registered_name: str,
    face_score: Optional[float],
    user_email: str,
) -> Dict[str, Any]:
    doc_type = (fields.get("document_type") or "Unknown").strip()
    id_number = (fields.get("id_number") or "").strip()
    id_ok, id_reason = validate_id_number(doc_type, id_number)
    age, birth_year = _age_from_dob(fields.get("dob") or "")
    name_ok = names_match(registered_name, fields.get("name") or "")
    dup = bool(id_number) and auth.id_used_by_other_user(_id_hash(id_number), user_email)
    return {
        "liveness_passed": liveness_conf >= DEFAULT_LIVENESS_THRESHOLD,
        "liveness_threshold": DEFAULT_LIVENESS_THRESHOLD,
        "id_syntax_valid": id_ok,
        "id_syntax_reason": id_reason,
        "dob_valid": age is not None and 0 <= age <= 115,
        "age_years": age,
        "birth_year": birth_year,
        "is_adult": (age is not None and age >= MIN_AGE),
        "name_match": name_ok,
        "face_match_score": None if face_score is None else round(face_score, 4),
        "face_match_threshold": FACE_MATCH_THRESHOLD,
        "face_match_passed": None if face_score is None else face_score >= FACE_MATCH_THRESHOLD,
        "id_already_used_by_other_account": dup,
        "document_assurance": "low" if doc_type in ("Student ID", "Government / Student ID", "Unknown") else "high",
    }


def _decide(checks: Dict[str, Any], liveness_conf: float, doc_type: str) -> Tuple[str, str]:
    """Pure rule engine -> (status, reasoning). The SLM can only soften an APPROVED, never override."""
    if not checks["liveness_passed"]:
        return "REJECTED", (
            f"Presentation attack or insufficient liveness confidence "
            f"({liveness_conf:.2f} < {DEFAULT_LIVENESS_THRESHOLD:.2f})."
        )
    if checks["dob_valid"] and not checks["is_adult"]:
        return "REJECTED", f"Applicant is under {MIN_AGE} per the ID document."
    score = checks["face_match_score"]
    if score is not None and score < FACE_REJECT_BELOW:
        return "REJECTED", f"Live face does not match the ID photo (similarity {score:.2f})."

    review: List[str] = []
    if not checks["id_syntax_valid"]:
        review.append(f"ID number failed validation ({checks['id_syntax_reason']})")
    if not checks["dob_valid"]:
        review.append("date of birth could not be read")
    if checks["name_match"] is not True:
        review.append("name on ID does not match the registered account name" if checks["name_match"] is False
                      else "name could not be read from the ID")
    if score is None:
        review.append("no face could be compared (ID photo not found)")
    elif score < FACE_MATCH_THRESHOLD:
        review.append(f"face similarity {score:.2f} is below threshold {FACE_MATCH_THRESHOLD:.2f}")
    if checks["id_already_used_by_other_account"]:
        review.append("this ID number was already approved for a different account")
    if review:
        return "MANUAL_REVIEW", f"Live human verified ({liveness_conf:.2f}) but: " + "; ".join(review) + "."

    return "APPROVED", (
        f"Real face verified via live video ({liveness_conf:.2f}); live face matches ID photo "
        f"({score:.2f}); {doc_type} number validated and name matches the registered account."
    )


# ----------------------------------------------------------------------------
# Local SLM (Ollama): explanation + optional downgrade only
# ----------------------------------------------------------------------------
def _select_ollama_model() -> Optional[str]:
    env_model = os.getenv("OLLAMA_MODEL", "").strip()
    try:
        resp = _local_http.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        resp.raise_for_status()
        installed = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        return None
    if not installed:
        return None
    if env_model:
        for name in installed:
            if name == env_model or name.startswith(f"{env_model}:"):
                return name
    for pref in PREFERRED_OLLAMA_MODELS:
        for name in installed:
            if name == pref or name.startswith(pref):
                return name
    return installed[0]


def warm_up_slm() -> None:
    """Load the model into memory at startup so the first real audit doesn't hit a cold-start timeout."""
    model = _select_ollama_model()
    if not model:
        return
    try:
        _local_http.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": "ok", "stream": False, "keep_alive": "30m",
                  "options": {"num_predict": 1}},
            timeout=OLLAMA_TIMEOUT,
        )
    except Exception:
        pass


def start_slm_warmup() -> None:
    threading.Thread(target=warm_up_slm, daemon=True).start()


def _extract_json_block(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise


def _query_slm(
    status: str, doc_type: str, masked_id: str, liveness_conf: float, checks: Dict[str, Any]
) -> Tuple[Dict[str, Any], str]:
    model_name = _select_ollama_model()
    if not model_name:
        return {}, "deterministic-auditor (Ollama not reachable / no model pulled)"
    # The SLM only sees non-identifying summary data: no name, no DOB, no full ID number.
    summary = {
        "document_type": doc_type,
        "id_number_masked": masked_id,
        "liveness_confidence": round(liveness_conf, 4),
        "liveness_passed": checks["liveness_passed"],
        "id_syntax_valid": checks["id_syntax_valid"],
        "age_ok": checks["is_adult"],
        "name_match": checks["name_match"],
        "face_match_score": checks["face_match_score"],
        "face_match_passed": checks["face_match_passed"],
        "id_reused_by_other_account": checks["id_already_used_by_other_account"],
        "rule_engine_verdict": status,
    }
    prompt = (
        "You are an on-device banking KYC compliance auditor. Review the verification summary and "
        "return ONLY valid JSON with keys: "
        '"kyc_status" (one of "APPROVED", "MANUAL_REVIEW", "REJECTED") and '
        '"audit_reasoning" (one or two sentences, no personal data).\n\n'
        f"Summary: {json.dumps(summary)}"
    )
    try:
        resp = _local_http.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "keep_alive": "30m",
                "options": {"temperature": 0.1, "num_predict": 160},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        resp.raise_for_status()
        return _extract_json_block(resp.json().get("response", "")), f"ollama:{model_name}"
    except Exception as exc:  # noqa: BLE001
        return {}, f"deterministic-auditor (Ollama fallback: {type(exc).__name__})"


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
async def _read_limited(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")
    return data


def _decode(data: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image data.")
    return frame


@router.post("/liveness", response_model=LivenessResult)
async def liveness_endpoint(
    files: List[UploadFile] = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    """Analyse 1-8 frames server-side. Score = the WORST frame (conservative). Exactly one face must be visible."""
    if not 1 <= len(files) <= MAX_FRAMES:
        raise HTTPException(status_code=400, detail=f"Send between 1 and {MAX_FRAMES} frames.")
    frames = [_decode(await _read_limited(f)) for f in files]

    def _work():
        results = [analyze_frame(fr) for fr in frames]
        embs = []
        for fr, res in zip(frames, results):
            if res["face_detected"] and len(res["faces"]) == 1:
                e = embed_largest_face(fr)
                if e is not None:
                    embs.append(e)
        return results, embs

    try:
        results, embs = await run_in_threadpool(_work)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    bad = next((r for r in results if not r["face_detected"]), None)
    if bad is not None:
        return LivenessResult(**bad, frames_analyzed=len(results))
    multi = next((r for r in results if len(r["faces"]) != 1), None)
    if multi is not None:
        multi = dict(multi)
        multi.update(is_live=False, label="Multiple Faces",
                     message=f"Exactly one face must be visible (found {len(multi['faces'])}).")
        return LivenessResult(**multi, frames_analyzed=len(results))

    worst = min(results, key=lambda r: r["confidence"])
    emb_bytes = emb_to_bytes(mean_embedding(embs)) if embs else None
    token = kycstore.create_attestation(current_user["id"], worst["confidence"], emb_bytes, len(results))
    out = dict(worst)
    out["message"] = f"{worst['label']} ({worst['confidence']:.1%}, worst of {len(results)} frame(s))"
    return LivenessResult(**out, frames_analyzed=len(results), liveness_token=token)


@router.post("/ocr", response_model=OcrResult)
async def ocr_endpoint(
    file: UploadFile = File(...),
    document_type: Optional[str] = Form(default=None),
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    try:
        contents = await _read_limited(file)
        fields, raw, lines = await extract_id_fields(contents, hint_doc_type=document_type)
        id_emb = await run_in_threadpool(embed_largest_face, _decode(contents))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc))
    scan_id = kycstore.create_scan(
        current_user["id"], fields, emb_to_bytes(id_emb) if id_emb is not None else None
    )
    return OcrResult(fields=fields, raw_text=raw, ocr_lines=lines, scan_id=scan_id, id_face_found=id_emb is not None)


@router.post("/verify", response_model=VerificationResult)
async def verify_endpoint(payload: VerifyPayload, current_user: Dict[str, Any] = Depends(get_current_user)):
    att, scan = kycstore.consume_evidence(current_user["id"], payload.liveness_token, payload.scan_id)
    fields: Dict[str, str] = scan["fields"]
    liveness_conf = float(att["confidence"])
    registered_name = current_user["full_name"]  # from the account, not from the request
    email = current_user["email"]

    face_score: Optional[float] = None
    if att["embedding"] and scan["embedding"]:
        face_score = cosine_score(emb_from_bytes(att["embedding"]), emb_from_bytes(scan["embedding"]))

    checks = _run_checks(liveness_conf, fields, registered_name, face_score, email)
    doc_type = (fields.get("document_type") or "Government / Student ID").strip()
    status, reasoning = _decide(checks, liveness_conf, doc_type)

    id_number = (fields.get("id_number") or "").strip()
    masked_id = mask_id_number(id_number) or "UNPARSED"

    slm_out, slm_engine = await run_in_threadpool(_query_slm, status, doc_type, masked_id, liveness_conf, checks)
    slm_status = str(slm_out.get("kyc_status") or "").upper()
    checks["slm_suggested_status"] = slm_status or None
    if status == "APPROVED" and slm_status in ("MANUAL_REVIEW", "REJECTED"):
        status = "MANUAL_REVIEW"  # SLM may only downgrade, and only to human review
        reasoning = "Rule checks passed but the local SLM flagged this case for human review: " + str(
            slm_out.get("audit_reasoning") or "no reason given"
        ).strip()[:300]
    elif slm_status == status and slm_out.get("audit_reasoning"):
        reasoning = str(slm_out["audit_reasoning"]).strip()[:300]

    _, birth_year = _age_from_dob(fields.get("dob") or "")
    entry = {
        "kyc_status": status,
        "liveness_confidence": round(liveness_conf, 4),
        "id_number_parsed": masked_id,
        "document_type": doc_type,
        "applicant_name": (fields.get("name") or registered_name).strip(),
        "dob_parsed": str(birth_year) if birth_year else "Unknown",
        "face_match_score": checks["face_match_score"],
        "audit_reasoning": reasoning,
        "slm_engine": slm_engine,
        "checks": checks,
        "user_ref": user_ref(email),
    }
    audit_hash = audit_mod.write_audit_entry(entry)
    auth.save_kyc_record(
        user_email=email,
        kyc_status=status,
        liveness_confidence=round(liveness_conf, 4),
        document_type=doc_type,
        id_number_masked=masked_id,
        id_hash=_id_hash(id_number) if id_number else "",
        audit_hash=audit_hash,
        audit_reasoning=reasoning,
    )
    public = {k: v for k, v in entry.items() if k != "user_ref"}
    return VerificationResult(**public, audit_hash=audit_hash)


def _visible_entries(user: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries = audit_mod.read_audit_entries()
    if is_admin(user):
        return entries
    ref = user_ref(user["email"])
    return [e for e in entries if e.get("entry", {}).get("user_ref") == ref]


@router.get("/audit")
def get_audit_log(current_user: Dict[str, Any] = Depends(get_current_user)):
    chain_valid, _total = audit_mod.verify_audit_chain()  # integrity of the WHOLE chain
    entries = _visible_entries(current_user)
    return {"chain_valid": chain_valid, "total_entries": len(entries), "entries": entries}


@router.get("/audit/download")
def download_audit_log(current_user: Dict[str, Any] = Depends(get_current_user)):
    entries = _visible_entries(current_user)
    if not entries:
        raise HTTPException(status_code=404, detail="No audit entries recorded yet.")
    body = "\n".join(json.dumps(e) for e in entries) + "\n"
    return Response(
        content=body,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="kyc_audit_trail.jsonl"'},
    )


@router.get("/report/{audit_hash}")
def download_compliance_report(audit_hash: str, current_user: Dict[str, Any] = Depends(get_current_user)):
    rec = audit_mod.find_audit_entry(audit_hash)
    # Same 404 for "not found" and "not yours" so hashes can't be probed.
    if rec is None or (
        not is_admin(current_user) and rec["entry"].get("user_ref") != user_ref(current_user["email"])
    ):
        raise HTTPException(status_code=404, detail="Audit record not found.")

    entry = rec["entry"]
    ts_iso = datetime.fromtimestamp(rec["timestamp"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    report = (
        "============================================================\n"
        "       ON-DEVICE VIDEO KYC COMPLIANCE AUDIT REPORT          \n"
        "============================================================\n"
        f"Timestamp (UTC)     : {ts_iso}\n"
        f"KYC Verdict         : {entry.get('kyc_status')}\n"
        f"Liveness Confidence : {entry.get('liveness_confidence')}\n"
        f"Face Match Score    : {entry.get('face_match_score')}\n"
        f"Document Type       : {entry.get('document_type')}\n"
        f"Applicant Name      : {entry.get('applicant_name')}\n"
        f"Birth Year          : {entry.get('dob_parsed')}\n"
        f"ID Number (masked)  : {entry.get('id_number_parsed')}\n"
        f"Auditing Engine     : {entry.get('slm_engine')}\n"
        f"Audit Reasoning     : {entry.get('audit_reasoning')}\n"
        "------------------------------------------------------------\n"
        f"Record SHA-256 Hash : {rec.get('hash')}\n"
        f"Previous Chain Hash : {rec.get('prev_hash')}\n"
        "============================================================\n"
    )
    return PlainTextResponse(
        content=report,
        headers={"Content-Disposition": f'attachment; filename="kyc_report_{audit_hash[:12]}.txt"'},
    )
