"""Facial detection, alignment, preprocessing, and Grad-CAM overlay utilities for FaceBranchNet."""

import base64
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch


FACE_IMG_SIZE = 112
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

_CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
_CASCADE_ALT_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml"
_FACE_CASCADE = cv2.CascadeClassifier(str(_CASCADE_PATH)) if _CASCADE_PATH.exists() else None
_FACE_CASCADE_ALT = cv2.CascadeClassifier(str(_CASCADE_ALT_PATH)) if _CASCADE_ALT_PATH.exists() else None


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image file for facial analysis.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detect_and_crop_face(rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Detect largest frontal face using dual Haar cascades (for webcam/photo uploads),
    or keep full image when already a tight FER crop (<= 64px).
    """
    h, w = rgb.shape[:2]
    if h <= 64 and w <= 64:
        return rgb, {"face_detected": True, "box": [0, 0, w, h], "source_size": [w, h]}

    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    faces = []
    for cas in (_FACE_CASCADE, _FACE_CASCADE_ALT):
        if cas is not None and not cas.empty():
            found = cas.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
            if len(found) > 0:
                faces = found
                break

    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        pad_x = int(fw * 0.12)
        pad_y = int(fh * 0.12)
        x1 = max(0, int(x) - pad_x)
        y1 = max(0, int(y) - pad_y)
        x2 = min(w, int(x + fw) + pad_x)
        y2 = min(h, int(y + fh) + pad_y)
        crop = rgb[y1:y2, x1:x2]
        return crop, {
            "face_detected": True,
            "box": [x1, y1, x2 - x1, y2 - y1],
            "source_size": [w, h],
        }

    # Center square fallback when cascade misses angled face
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = rgb[y0 : y0 + side, x0 : x0 + side]
    return crop, {"face_detected": False, "box": [x0, y0, side, side], "source_size": [w, h]}


def preprocess_face_rgb(rgb: np.ndarray, size: int = FACE_IMG_SIZE) -> torch.Tensor:
    """Resize cropped face to (3, size, size) ImageNet-normalized tensor."""
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1)).float()


def render_gradcam_overlay(face_crop_rgb: np.ndarray, cam_grid: np.ndarray, size: int = 224) -> str:
    """Blend Grad-CAM spatial attention map over the cropped face and return base64 PNG data URL."""
    base = cv2.resize(face_crop_rgb, (size, size), interpolation=cv2.INTER_CUBIC)
    cam = np.maximum(0.0, cam_grid.astype(np.float32))
    cam = cam / max(float(cam.max()), 1e-6)
    # Bilinear + clip prevents INTER_CUBIC ringing/uint8 wraparound spots on peaks/edges
    cam_resized = np.clip(cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heat_bgr = cv2.applyColorMap(np.uint8(np.round(255.0 * cam_resized)), colormap)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 0.60, heat_rgb, 0.40, 0)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
