from __future__ import annotations

import numpy as np
from core.image_io import to_gray

try:
    import cv2
except ImportError:
    cv2 = None


def _blur(image: np.ndarray, radius: float) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Blur expects a finite 2D image")
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Blur radius must be a finite non-negative number")
    if radius <= 0 or image.size == 0:
        return image.copy()
    if cv2 is not None:
        k = max(3, int(round(radius * 4)) | 1)
        return cv2.GaussianBlur(image, (k, k), radius, borderType=cv2.BORDER_REFLECT_101)
    r = max(1, int(round(radius)))
    mode = "reflect" if min(image.shape) > 1 else "edge"
    padded = np.pad(image, ((0, 0), (r, r)), mode=mode)
    horizontal = sum(padded[:, i:i + image.shape[1]] for i in range(2 * r + 1)) / (2 * r + 1)
    padded = np.pad(horizontal, ((r, r), (0, 0)), mode=mode)
    return sum(padded[i:i + image.shape[0], :] for i in range(2 * r + 1)) / (2 * r + 1)


def _gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Gradient expects a 2D image")
    if image.shape[0] < 2:
        gy = np.zeros_like(image)
    else:
        gy = np.gradient(image, axis=0)
    if image.shape[1] < 2:
        gx = np.zeros_like(image)
    else:
        gx = np.gradient(image, axis=1)
    return gy, gx


def generate_height(source: np.ndarray, method: str = "luminance", contrast: float = 1.0,
                    brightness: float = 0.0, detail: float = 0.0, blur: float = 0.0,
                    invert: bool = False) -> np.ndarray:
    gray = to_gray(source)
    if gray.size == 0:
        raise ValueError("Cannot generate a height map from an empty image")
    if method == "edges":
        gy, gx = _gradient(gray)
        result = np.hypot(gx, gy)
        lo, hi = float(result.min()), float(result.max())
        result = (result - lo) / (hi - lo) if hi > lo else np.zeros_like(result)
    elif method == "combined":
        gy, gx = _gradient(gray)
        edge = np.hypot(gx, gy)
        edge /= max(float(edge.max()), 1e-8)
        result = np.clip(gray * 0.8 + edge * 0.2, 0.0, 1.0)
    elif method in ("grayscale", "luminance"):
        result = gray.copy()
    else:
        raise ValueError(f"Unknown height method: {method}")
    contrast, brightness, detail, blur = map(float, (contrast, brightness, detail, blur))
    values = (contrast, brightness, detail, blur)
    if not all(np.isfinite(v) for v in values) or contrast < 0 or blur < 0:
        raise ValueError("Height parameters must be finite; contrast and blur must be non-negative")
    if blur > 0:
        result = _blur(result, blur)
    if detail:
        base = _blur(result, max(1.0, blur + 1.0))
        result = result + (result - base) * float(detail)
    result = (result - 0.5) * float(contrast) + 0.5 + float(brightness)
    result = np.clip(result, 0.0, 1.0)
    if invert:
        result = 1.0 - result
    return np.round(result * 255).astype(np.uint8)
