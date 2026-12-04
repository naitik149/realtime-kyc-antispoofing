"""Pydantic request and response schemas for Auth and KYC endpoints."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    email: str
    phone: str = ""
    full_name: str
    password: str = Field(min_length=8)


class VerifyContactRequest(BaseModel):
    email: str
    email_otp: str
    phone_otp: str = ""


class ResendOtpRequest(BaseModel):
    email: str


class LoginRequest(BaseModel):
    email: str
    password: str


class FaceDetectionBox(BaseModel):
    bbox: List[int]
    det_confidence: float
    confidence: float
    is_live: bool
    label: str
    real_logit: float
    spoof_logit: float


class LivenessResult(BaseModel):
    face_detected: bool
    confidence: float
    is_live: bool
    label: str
    message: str
    inference_ms: float
    faces: List[FaceDetectionBox]
    frames_analyzed: int = 1
    # Opaque, single-use, server-side handle to this liveness evidence (None if no usable face).
    liveness_token: Optional[str] = None


class OcrResult(BaseModel):
    fields: Dict[str, str]
    raw_text: str
    ocr_lines: List[str]
    scan_id: str
    id_face_found: bool


class VerifyPayload(BaseModel):
    """Clients no longer send liveness scores or ID fields; they reference server-side evidence."""

    liveness_token: str
    scan_id: str


class VerificationResult(BaseModel):
    kyc_status: str
    liveness_confidence: float
    id_number_parsed: str  # masked, e.g. XXXXXXXX4362
    document_type: str
    applicant_name: str
    dob_parsed: str  # year only
    face_match_score: Optional[float] = None
    audit_reasoning: str
    audit_hash: str
    slm_engine: str
    checks: Dict[str, Any]
