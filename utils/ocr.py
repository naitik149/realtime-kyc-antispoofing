"""ID document OCR and structured field parser (Passport, DL, Aadhaar, Student ID, Voter ID, PAN)."""

from __future__ import annotations

import os
import re
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_reader_lock = threading.Lock()
_reader = None

DOC_TYPE_KEYWORDS = {
    "PAN Card": ["income tax", "permanent account number", "pan"],
    "Aadhaar Card": ["aadhaar", "aadhar", "unique identification", "uidai", "mera aadhaar"],
    "Passport": ["passport", "republic of india", "p<ind", "nationality", "country code"],
    "Driver's Licence": ["driving licence", "driving license", "driver licence", "transport", "dl no", "m/cycl", "lmv"],
    "Voter ID": ["election commission", "elector", "epic", "voter id", "identity card"],
    "Student ID": ["student", "university", "college", "institute", "roll no", "enrollment", "valid upto", "academic"],
}

ID_PATTERNS = {
    "PAN Card": re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b"),
    "Aadhaar Card": re.compile(r"\b(\d{4}[ \t-]?\d{4}[ \t-]?\d{4})\b"),
    "Voter ID": re.compile(r"\b([A-Z]{3}[0-9]{7})\b"),
    "Passport": re.compile(r"\b([A-Z][0-9]{7})\b"),
    "Driver's Licence": re.compile(
        r"\b([A-Z]{2}[ \t-]?\d{2}[ \t-]?(?:19|20)\d{2}[ \t-]?\d{6,7}|[A-Z]{2}\d{13})\b"
    ),
    "Student ID": re.compile(r"\b([A-Z0-9]{2,6}[-/]?[A-Z0-9]{3,12})\b"),
}

DOB_PATTERN = re.compile(
    r"\b((?:0?[1-9]|[12]\d|3[01])[/-](?:0?[1-9]|1[0-2])[/-](?:19|20)\d{2}"
    r"|(?:19|20)\d{2}[/-](?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01]))\b"
)
YOB_PATTERN = re.compile(r"(?:year of birth|yob)\s*[:\-]?\s*((?:19|20)\d{2})", re.I)

IGNORE_NAME_WORDS = {
    "government", "india", "income", "tax", "department", "permanent", "account",
    "number", "unique", "identification", "authority", "election", "commission",
    "driving", "licence", "license", "passport", "republic", "student", "identity",
    "card", "father", "mother", "husband", "date", "birth", "dob", "year", "male",
    "female", "transgender", "address", "signature", "valid", "issue", "expiry",
    "aadhaar", "aadhar", "voter", "university", "college", "institute",
}


def _get_reader():
    global _reader
    if _reader is None:
        with _reader_lock:
            if _reader is None:
                import easyocr

                langs_raw = os.getenv("OCR_LANGS", "en")
                langs = [l.strip() for l in langs_raw.split(",") if l.strip()] or ["en"]
                _reader = easyocr.Reader(langs, gpu=False)
    return _reader


def _detect_document_type(joined_lower: str, hint: Optional[str] = None) -> str:
    best_type = "Government / Student ID"
    best_score = 0
    for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in joined_lower)
        if score > best_score:
            best_score = score
            best_type = doc_type
    if best_score > 0:
        return best_type
    # Fallback regex-based detection
    upper_text = joined_lower.upper()
    if ID_PATTERNS["PAN Card"].search(upper_text):
        return "PAN Card"
    if ID_PATTERNS["Aadhaar Card"].search(upper_text):
        return "Aadhaar Card"
    if ID_PATTERNS["Voter ID"].search(upper_text):
        return "Voter ID"
    if ID_PATTERNS["Driver's Licence"].search(upper_text):
        return "Driver's Licence"
    if ID_PATTERNS["Passport"].search(upper_text):
        return "Passport"
    # Detection inconclusive: only now fall back to the user's hint. A user-chosen type
    # must never override what the document itself says (e.g. picking "Student ID" to
    # dodge the strict ID-number checks).
    if hint and hint != "Auto-detect":
        return hint
    return best_type


def _extract_id_number(lines: List[str], doc_type: str) -> str:
    upper_lines = [ln.upper() for ln in lines]

    # Search type-specific pattern line-by-line first
    if doc_type in ID_PATTERNS and doc_type != "Student ID":
        pat = ID_PATTERNS[doc_type]
        for ln in upper_lines:
            match = pat.search(ln)
            if match:
                return re.sub(r"\s+", " ", match.group(1)).strip()

    # Search Student ID lines near student/roll/id keywords
    if doc_type == "Student ID":
        for ln in lines:
            low = ln.lower()
            if any(k in low for k in ("id", "roll", "enroll", "reg", "student", "code")):
                m = re.search(r"[:\-#]?\s*([A-Z0-9][A-Z0-9\-/]{4,18})", ln.upper())
                if m and any(ch.isdigit() for ch in m.group(1)):
                    return m.group(1)

    # Cross-pattern fallback line-by-line across strict document patterns
    for key in ("PAN Card", "Aadhaar Card", "Driver's Licence", "Voter ID", "Passport"):
        pat = ID_PATTERNS[key]
        for ln in upper_lines:
            match = pat.search(ln)
            if match:
                return re.sub(r"\s+", " ", match.group(1)).strip()

    return ""


def _extract_dob(lines: List[str]) -> str:
    # Prefer line mentioning DOB / Birth
    for ln in lines:
        if any(k in ln.lower() for k in ("dob", "birth", "d.o.b")):
            m = DOB_PATTERN.search(ln)
            if m:
                return m.group(1)
            ym = YOB_PATTERN.search(ln)
            if ym:
                return ym.group(1)
    # Otherwise first valid date pattern (not likely issue/expiry if labeled)
    for ln in lines:
        low = ln.lower()
        if any(k in low for k in ("issue", "expiry", "valid", "doi", "doe")):
            continue
        m = DOB_PATTERN.search(ln)
        if m:
            return m.group(1)
    for ln in lines:
        ym = YOB_PATTERN.search(ln)
        if ym:
            return ym.group(1)
    return ""


def _looks_like_person_name(text: str) -> bool:
    clean = re.sub(r"[^A-Za-z\s.]", "", text).strip()
    if len(clean) < 4 or len(clean) > 45:
        return False
    if any(ch.isdigit() for ch in text):
        return False
    tokens = [t.lower() for t in clean.split() if len(t) > 1]
    if not tokens or len(tokens) > 4:
        return False
    if any(t in IGNORE_NAME_WORDS for t in tokens):
        return False
    return True


def _extract_name(lines: List[str]) -> str:
    # Explicit "Name:" label
    for idx, ln in enumerate(lines):
        m = re.search(r"(?:^|\b)name\s*[:\-]\s*(.+)$", ln, re.I)
        if m:
            cand = m.group(1).strip()
            if _looks_like_person_name(cand):
                return cand.title()
            if idx + 1 < len(lines) and _looks_like_person_name(lines[idx + 1]):
                return lines[idx + 1].strip().title()

    # Line immediately above DOB often holds cardholder name on PAN/Aadhaar
    for idx, ln in enumerate(lines):
        if DOB_PATTERN.search(ln) or "dob" in ln.lower() or "birth" in ln.lower():
            if idx > 0 and _looks_like_person_name(lines[idx - 1]):
                return lines[idx - 1].strip().title()

    # Best alphabetic candidate
    for ln in lines:
        if _looks_like_person_name(ln):
            return ln.strip().title()
    return ""


def parse_id_text(lines: List[str], hint_doc_type: Optional[str] = None) -> Dict[str, str]:
    """Parse structured KYC fields from OCR text lines."""
    clean_lines = [ln.strip() for ln in lines if ln and ln.strip()]
    joined_lower = "\n".join(clean_lines).lower()
    doc_type = _detect_document_type(joined_lower, hint=hint_doc_type)
    id_number = _extract_id_number(clean_lines, doc_type)
    dob = _extract_dob(clean_lines)
    name = _extract_name(clean_lines)

    return {
        "document_type": doc_type,
        "name": name,
        "dob": dob,
        "id_number": id_number,
    }


def _preprocess_id_image(img_bgr: np.ndarray, enhanced: bool = False) -> np.ndarray:
    """Upscale an ID image; an optional contrast pass rescues dim/glare-heavy cards."""
    h, w = img_bgr.shape[:2]
    if max(h, w) < 1000:
        scale = 1000.0 / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    if enhanced:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
        img_bgr = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        img_bgr = cv2.detailEnhance(img_bgr, sigma_s=8, sigma_r=0.15)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _merge_ocr_lines(*passes: List[str]) -> List[str]:
    """Keep text order while removing duplicate OCR results from retry passes."""
    seen = set()
    merged: List[str] = []
    for lines in passes:
        for line in lines:
            clean = str(line).strip()
            key = re.sub(r"\W+", "", clean).lower()
            if clean and key and key not in seen:
                seen.add(key)
                merged.append(clean)
    return merged


async def extract_id_fields(
    image_bytes: bytes, hint_doc_type: Optional[str] = None
) -> Tuple[Dict[str, str], str, List[str]]:
    """Run EasyOCR on uploaded ID image bytes and return (fields, raw_text, lines)."""
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode ID image. Upload a valid JPG or PNG file.")

    reader = _get_reader()
    primary: List[str] = reader.readtext(_preprocess_id_image(img), detail=0, paragraph=False)
    fields = parse_id_text(primary, hint_doc_type=hint_doc_type)
    # A second local pass is only necessary when the first pass missed a core field.
    # It is especially helpful for photos taken under uneven light, without slowing
    # down clean cards.
    if not fields.get("id_number") or not fields.get("name") or not fields.get("dob"):
        retry: List[str] = reader.readtext(_preprocess_id_image(img, enhanced=True), detail=0, paragraph=False)
        lines = _merge_ocr_lines(primary, retry)
        fields = parse_id_text(lines, hint_doc_type=hint_doc_type)
    else:
        lines = primary
    raw_text = "\n".join(lines)
    return fields, raw_text, lines


# ----------------------------------------------------------------------------
# ID-number validation and masking (used by the verification endpoint)
# ----------------------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    """Checksum used by the 12-digit Aadhaar number (catches most OCR digit misreads)."""
    digits = re.sub(r"\D", "", number)
    if len(digits) != 12 or digits[0] in "01":
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


_PAN_HOLDER_TYPES = set("PCHFATBLJG")


def validate_id_number(doc_type: str, id_number: str) -> Tuple[bool, str]:
    """Return (is_valid, reason). Stricter than the regex used for OCR candidate search."""
    num = (id_number or "").strip().upper()
    if not num:
        return False, "ID number missing"
    if doc_type == "Aadhaar Card":
        if not ID_PATTERNS[doc_type].fullmatch(num):
            return False, "Aadhaar must be 12 digits"
        if not verhoeff_valid(num):
            return False, "Aadhaar checksum (Verhoeff) failed - likely OCR misread or invalid number"
        return True, "ok"
    if doc_type == "PAN Card":
        if not ID_PATTERNS[doc_type].fullmatch(num):
            return False, "PAN format invalid"
        if num[3] not in _PAN_HOLDER_TYPES:
            return False, "PAN 4th character is not a valid holder type"
        return True, "ok"
    if doc_type in ID_PATTERNS and doc_type != "Student ID":
        return (True, "ok") if ID_PATTERNS[doc_type].fullmatch(num) else (False, f"{doc_type} number format invalid")
    # Student ID / unknown document: only a loose sanity check is possible
    return (True, "ok (low-assurance document)") if len(num) >= 5 else (False, "ID number too short")


def normalize_id_number(id_number: str) -> str:
    return re.sub(r"[\s\-]", "", (id_number or "").upper())


def mask_id_number(id_number: str) -> str:
    """Keep only the last 4 characters, e.g. 'XXXXXXXX4362'. Raw ID numbers are never logged."""
    norm = normalize_id_number(id_number)
    if not norm:
        return ""
    return ("X" * max(0, len(norm) - 4)) + norm[-4:]
