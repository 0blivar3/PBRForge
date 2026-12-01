from __future__ import annotations

import numpy as np
from core.image_io import to_gray
from generators.height import _blur


def generate_normal(height: np.ndarray, strength: float = 4.0, blur: float = 0.0,
                    convention: str = "opengl") -> np.ndarray:
    raw = np.asarray(height)
    if raw.size == 0:
        raise ValueError("Cannot generate a normal map from an empty height map")
    if raw.ndim == 3:
        h = to_gray(raw)
    elif raw.ndim == 2:
        if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all():
            raise ValueError("Height map must contain finite numeric values")
        if np.issubdtype(raw.dtype, np.floating):
            scale = 1.0 if raw.min() >= 0.0 and raw.max() <= 1.0 else 255.0
        else:
            scale = 65535.0 if raw.dtype == np.uint16 else 255.0
        h = np.clip(raw.astype(np.float32) / scale, 0.0, 1.0)
    else:
        raise ValueError(f"Expected a 2D height map or RGB(A) image; got {raw.shape}")
    strength, blur = float(strength), float(blur)
    if not np.isfinite(strength) or not np.isfinite(blur) or strength < 0 or blur < 0:
        raise ValueError("Normal strength and blur must be finite and non-negative")
    if blur > 0:
        h = _blur(h, blur)
    dy = np.gradient(h, axis=0) if h.shape[0] > 1 else np.zeros_like(h)
    dx = np.gradient(h, axis=1) if h.shape[1] > 1 else np.zeros_like(h)
    nx = -dx * strength * max(1, h.shape[1])
    ny = -dy * strength * max(1, h.shape[0])
    if convention.lower() in ("directx", "dx", "y-"):
        ny = -ny
    elif convention.lower() not in ("opengl", "gl", "y+"):
        raise ValueError("Convention must be OpenGL or DirectX")
    nz = np.ones_like(h)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    normal = np.stack((nx / length, ny / length, nz / length), axis=-1)
    return np.round(np.clip(normal * 0.5 + 0.5, 0.0, 1.0) * 255).astype(np.uint8)
