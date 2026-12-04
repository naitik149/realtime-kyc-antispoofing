"""Shared ONNX face detection and MiniFASNetV2-SE liveness inference."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .paths import MODELS_DIR

LIVENESS_MODEL_PATH = MODELS_DIR / "liveness_model.onnx"
DETECTOR_MODEL_PATH = MODELS_DIR / "detector_quantized.onnx"
MODEL_IMG_SIZE = 128
BBOX_EXPANSION_FACTOR = 1.5
DEFAULT_LIVENESS_THRESHOLD = 0.80

_lock = threading.Lock()
_liveness_session: Optional[ort.InferenceSession] = None
_liveness_input_name: Optional[str] = None
_detector_instance: Any = None
_haar_cascade: Any = None


def get_liveness_session() -> Tuple[ort.InferenceSession, str]:
    """Lazily initialize and cache the ONNX Runtime CPU session."""
    global _liveness_session, _liveness_input_name
    if _liveness_session is None:
        with _lock:
            if _liveness_session is None:
                if not LIVENESS_MODEL_PATH.exists():
                    raise FileNotFoundError(
                        f"Liveness ONNX model not found at {LIVENESS_MODEL_PATH}"
                    )
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                _liveness_session = ort.InferenceSession(
                    str(LIVENESS_MODEL_PATH),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                _liveness_input_name = _liveness_session.get_inputs()[0].name
    return _liveness_session, _liveness_input_name  # type: ignore[return-value]


def _get_haar_cascade():
    global _haar_cascade
    if _haar_cascade is None:
        _haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    return _haar_cascade


def get_face_detector():
    """Lazily initialize OpenCV YuNet quantized detector when available."""
    global _detector_instance
    if _detector_instance is None:
        with _lock:
            if _detector_instance is None and DETECTOR_MODEL_PATH.exists():
                try:
                    _detector_instance = cv2.FaceDetectorYN.create(
                        str(DETECTOR_MODEL_PATH),
                        "",
                        (320, 320),
                        0.70,
                        0.30,
                        5000,
                    )
                except Exception:
                    _detector_instance = None
    return _detector_instance


def detect_faces(frame_rgb: np.ndarray, min_face_size: int = 48) -> List[Tuple[int, int, int, int, float]]:
    """Detect faces in an RGB frame and return [(x, y, w, h, det_conf), ...]."""
    img_h, img_w = frame_rgb.shape[:2]
    detector = get_face_detector()
    results: List[Tuple[int, int, int, int, float]] = []

    if detector is not None:
        with _lock:
            detector.setInputSize((img_w, img_h))
            # YuNet expects BGR input (frame_rgb is RGB here), so convert back.
            _, raw_faces = detector.detect(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        if raw_faces is not None:
            for face in raw_faces:
                x, y, w, h = [int(v) for v in face[:4]]
                conf = float(face[14])
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(img_w, x + w)
                y2 = min(img_h, y + h)
                cw, ch = x2 - x1, y2 - y1
                if cw >= min_face_size and ch >= min_face_size:
                    results.append((x1, y1, cw, ch, conf))
        if results:
            return results

    # Fallback to Haar Cascade if YuNet model is absent or missed angled faces
    cascade = _get_haar_cascade()
    if cascade.empty():  # cascade XML missing in this OpenCV build: no fallback available
        return results
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    haar_faces = cascade.detectMultiScale(
        gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_face_size, min_face_size)
    )
    for x, y, w, h in haar_faces:
        results.append((int(x), int(y), int(w), int(h), 1.0))
    return results


def crop_expanded_face(
    img_rgb: np.ndarray, bbox: Tuple[int, int, int, int], expansion: float = BBOX_EXPANSION_FACTOR
) -> np.ndarray:
    """Extract an expanded square face crop with reflection padding (matching facenox)."""
    orig_h, orig_w = img_rgb.shape[:2]
    x, y, w, h = bbox
    max_dim = max(w, h)
    cx = x + w / 2.0
    cy = y + h / 2.0
    crop_size = max(1, int(max_dim * expansion))
    x0 = int(cx - crop_size / 2.0)
    y0 = int(cy - crop_size / 2.0)

    crop_x1 = max(0, x0)
    crop_y1 = max(0, y0)
    crop_x2 = min(orig_w, x0 + crop_size)
    crop_y2 = min(orig_h, y0 + crop_size)

    top_pad = max(0, -y0)
    left_pad = max(0, -x0)
    bottom_pad = max(0, (y0 + crop_size) - orig_h)
    right_pad = max(0, (x0 + crop_size) - orig_w)

    if crop_x2 > crop_x1 and crop_y2 > crop_y1:
        sub = img_rgb[crop_y1:crop_y2, crop_x1:crop_x2, :]
    else:
        sub = np.zeros((0, 0, 3), dtype=img_rgb.dtype)

    return cv2.copyMakeBorder(
        sub, top_pad, bottom_pad, left_pad, right_pad, cv2.BORDER_REFLECT_101
    )


def preprocess_crop(crop_rgb: np.ndarray, target_size: int = MODEL_IMG_SIZE) -> np.ndarray:
    """Letterbox resize to 128x128, normalize to [0, 1], and transpose to CHW."""
    old_h, old_w = crop_rgb.shape[:2]
    ratio = float(target_size) / max(old_h, old_w)
    new_h, new_w = max(1, int(old_h * ratio)), max(1, int(old_w * ratio))
    interp = cv2.INTER_LANCZOS4 if ratio > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(crop_rgb, (new_w, new_h), interpolation=interp)

    delta_w = target_size - new_w
    delta_h = target_size - new_h
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_REFLECT_101
    )
    return padded.transpose(2, 0, 1).astype(np.float32) / 255.0


def _logits_to_prob_live(raw_logits: np.ndarray) -> Tuple[float, float, float]:
    """Convert facenox 2-class logits [real, spoof] to live probability."""
    if raw_logits.shape[-1] == 1:
        val = float(raw_logits[0])
        prob = val if 0.0 <= val <= 1.0 else 1.0 / (1.0 + math.exp(-val))
        return prob, val, 0.0
    real_logit = float(raw_logits[0])
    spoof_logit = float(raw_logits[1])
    diff = max(-60.0, min(60.0, real_logit - spoof_logit))
    prob_live = 1.0 / (1.0 + math.exp(-diff))
    return prob_live, real_logit, spoof_logit


def analyze_frame(
    frame_bgr: np.ndarray, threshold: float = DEFAULT_LIVENESS_THRESHOLD
) -> Dict[str, Any]:
    """Run face detection + MiniFASNetV2-SE INT8 liveness on a BGR frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Empty or invalid image frame.")

    t0 = time.perf_counter()
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    detections = detect_faces(frame_rgb)

    if not detections:
        return {
            "face_detected": False,
            "confidence": 0.0,
            "is_live": False,
            "label": "No Face Detected",
            "message": "Position your face clearly inside the camera frame.",
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "faces": [],
        }

    session, input_name = get_liveness_session()
    crops = [
        preprocess_crop(crop_expanded_face(frame_rgb, (x, y, w, h)))
        for x, y, w, h, _ in detections
    ]
    batch = np.stack(crops, axis=0).astype(np.float32)
    outputs = session.run(None, {input_name: batch})[0]

    faces_out: List[Dict[str, Any]] = []
    for (x, y, w, h, det_conf), logits in zip(detections, outputs):
        prob_live, real_logit, spoof_logit = _logits_to_prob_live(logits)
        is_live = prob_live >= threshold
        label = "Live Human" if is_live else "Presentation Attack/Spoof Detected"
        faces_out.append(
            {
                "bbox": [x, y, w, h],
                "det_confidence": round(det_conf, 4),
                "confidence": round(prob_live, 4),
                "is_live": is_live,
                "label": label,
                "real_logit": round(real_logit, 4),
                "spoof_logit": round(spoof_logit, 4),
            }
        )

    # Primary face is the largest bounding box in the frame
    primary = max(faces_out, key=lambda f: f["bbox"][2] * f["bbox"][3])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "face_detected": True,
        "confidence": primary["confidence"],
        "is_live": primary["is_live"],
        "label": primary["label"],
        "message": f"{primary['label']} ({primary['confidence']:.1%})",
        "inference_ms": elapsed_ms,
        "faces": faces_out,
    }


def annotate_frame(frame_bgr: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    """Draw Green ('Live Human') or Red ('Presentation Attack/Spoof Detected') boxes."""
    out = frame_bgr.copy()
    for face in result.get("faces", []):
        x, y, w, h = face["bbox"]
        is_live = face["is_live"]
        color = (72, 187, 120) if is_live else (60, 60, 235)  # BGR: Green / Red
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        tag = f"{face['label']} ({face['confidence']:.0%})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_top = max(0, y - th - 10)
        cv2.rectangle(out, (x, y_top), (x + tw + 10, y), color, -1)
        cv2.putText(
            out,
            tag,
            (x + 5, max(th + 2, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    ms = result.get("inference_ms", 0.0)
    fps = 1000.0 / ms if ms > 0 else 0.0
    hud = f"CPU Liveness: {ms:.1f} ms ({fps:.0f} FPS)"
    cv2.putText(out, hud, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
    return out
