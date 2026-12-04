"""On-device face embedding + matching (OpenCV SFace) for live-selfie vs ID-photo comparison."""

from __future__ import annotations

import threading
from typing import Any, Optional

import cv2
import numpy as np

from . import liveness as _lv
from .paths import MODELS_DIR

SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface.onnx"
# OpenCV's documented cosine threshold for SFace (same person if score >= 0.363)
DEFAULT_MATCH_THRESHOLD = 0.363

_recognizer: Any = None
_rec_lock = threading.Lock()


def get_recognizer():
    global _recognizer
    if _recognizer is None:
        with _rec_lock:
            if _recognizer is None:
                if not SFACE_MODEL_PATH.exists():
                    raise FileNotFoundError(f"SFace model not found at {SFACE_MODEL_PATH}")
                _recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
    return _recognizer


def _detect_rows(frame_bgr: np.ndarray) -> Optional[np.ndarray]:
    detector = _lv.get_face_detector()
    if detector is None:
        return None
    h, w = frame_bgr.shape[:2]
    with _lv._lock:
        detector.setInputSize((w, h))
        _, rows = detector.detect(frame_bgr)
    return rows


def embed_largest_face(frame_bgr: np.ndarray, min_face_size: int = 24) -> Optional[np.ndarray]:
    """Return a (1,128) SFace embedding of the largest face, or None if no face is found.

    ID photos are small, so if nothing is found the image is retried at 2x scale.
    """
    for scale in (1.0, 2.0):
        img = frame_bgr if scale == 1.0 else cv2.resize(
            frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
        rows = _detect_rows(img)
        if rows is None or len(rows) == 0:
            continue
        rows = [r for r in rows if r[2] >= min_face_size and r[3] >= min_face_size]
        if not rows:
            continue
        best = max(rows, key=lambda r: float(r[2]) * float(r[3]))
        rec = get_recognizer()
        aligned = rec.alignCrop(img, best)
        return rec.feature(aligned).astype(np.float32)
    return None


def cosine_score(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    a = np.asarray(emb_a, dtype=np.float32).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def mean_embedding(embs: list) -> np.ndarray:
    return np.mean(np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embs]), axis=0)


def emb_to_bytes(emb: np.ndarray) -> bytes:
    return np.asarray(emb, dtype=np.float32).reshape(-1).tobytes()


def emb_from_bytes(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()
