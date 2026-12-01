from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".tga", ".webp"}
MAX_IMAGE_PIXELS = 100_000_000


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported image format: {path.suffix or '(no extension)'}")
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image dimensions are invalid or exceed {MAX_IMAGE_PIXELS:,} pixels")
        image = ImageOps.exif_transpose(image)
        # Preserve grayscale precision until the final conversion to the app's 8-bit pipeline.
        if image.mode not in ("RGB", "RGBA", "L", "I", "I;16", "I;16L", "I;16B"):
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        arr = np.asarray(image).copy()
    if arr.ndim == 2 and arr.dtype in (np.uint16, np.int32):
        # Keep 16-bit grayscale source data intact for height/displacement workflows.
        return np.ascontiguousarray(np.clip(arr, 0, 65535).astype(np.uint16))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported decoded image shape: {arr.shape}")
    return np.ascontiguousarray(arr)


def to_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4)):
        raise ValueError(f"Expected grayscale, RGB or RGBA image; got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError("Image must contain finite numeric values")
    is_16bit = arr.dtype == np.uint16 or (
        np.issubdtype(arr.dtype, np.integer) and arr.size > 0 and int(arr.max()) > 255
    )
    scale = 1.0 if np.issubdtype(arr.dtype, np.floating) and (arr.size == 0 or float(arr.max()) <= 1.0) else (
        65535.0 if is_16bit else 255.0
    )
    if arr.ndim == 2 or arr.shape[2] == 1:
        plane = arr if arr.ndim == 2 else arr[..., 0]
        return np.clip(plane.astype(np.float32) / scale, 0.0, 1.0)
    rgb = arr[..., :3].astype(np.float32) / scale
    return np.clip(0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2], 0.0, 1.0)


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4)):
        raise ValueError(f"Unsupported image shape for export: {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError("Image contains invalid numeric values")
    if arr.dtype == np.uint16 and arr.ndim == 2 and path.suffix.lower() in (".png", ".tif", ".tiff"):
        Image.fromarray(arr).save(path)
        return
    if arr.dtype != np.uint8:
        if arr.dtype == np.uint16:
            arr = np.rint(arr.astype(np.float32) / 257.0)
        elif np.issubdtype(arr.dtype, np.floating) and (arr.size == 0 or float(arr.max()) <= 1.0):
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    Image.fromarray(np.ascontiguousarray(arr)).save(path)


def test_image_io_preserves_16bit_grayscale(tmp_path):
    from core.image_io import load_image, save_image, to_gray
    image = np.array([[0, 1024], [32768, 65535]], dtype=np.uint16)
    path = tmp_path / "height16.png"
    save_image(path, image)
    loaded = load_image(path)
    assert loaded.dtype == np.uint16
    assert loaded.ndim == 2
    assert np.allclose(to_gray(loaded), image / 65535.0, atol=1e-6)
