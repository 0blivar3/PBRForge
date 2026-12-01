from __future__ import annotations

import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PIL import Image

PROJECT_VERSION = 1
MAX_PROJECT_BYTES = 1_000_000_000
MAX_TEXTURE_BYTES = 512_000_000
MAX_TEXTURE_PIXELS = 100_000_000
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not _SAFE_KEY.fullmatch(key) or key == "source":
        raise ValueError(f"Invalid or reserved map name: {key!r}")
    return key


def _encode_png(array: np.ndarray) -> bytes:
    arr = np.asarray(array)
    if (arr.ndim not in (2, 3) or arr.shape[0] <= 0 or arr.shape[1] <= 0
            or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4))):
        raise ValueError(f"Unsupported project texture shape: {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr).all():
        raise ValueError("Project textures must contain finite numeric values")
    if np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize == 2:
        arr = arr.astype(np.uint16)
    if arr.dtype == np.uint16 and arr.ndim == 2:
        pass  # Keep 16-bit grayscale height/displacement data lossless in PNG.
    else:
        if arr.dtype == np.uint16:
            arr = np.rint(arr.astype(np.float32) / 257.0)
        elif np.issubdtype(arr.dtype, np.floating) and (arr.size == 0 or float(arr.max()) <= 1.0):
            arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buffer, format="PNG")
    return buffer.getvalue()


def save_project(path: str | Path, source: np.ndarray, maps: dict[str, np.ndarray],
                 name: str, settings: dict | None = None) -> None:
    path = Path(path)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Project name cannot be empty")
    clean_maps = {_validate_key(key): value for key, value in maps.items()}
    settings = {} if settings is None else settings
    try:
        settings_json = json.dumps(settings, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Project settings are not JSON serializable: {exc}") from exc
    arrays = {"source": source, **clean_maps}
    encoded = {key: _encode_png(array) for key, array in arrays.items()}
    if sum(map(len, encoded.values())) > MAX_PROJECT_BYTES:
        raise ValueError("Project textures exceed the 1 GB project limit")
    manifest = {
        "format": "PBRForge", "version": PROJECT_VERSION, "name": name.strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "settings": json.loads(settings_json), "maps": list(arrays),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(temporary_name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("project.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for key, data in encoded.items():
                archive.writestr(f"textures/{key}.png", data)
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_project(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size > MAX_PROJECT_BYTES:
        raise ValueError("Project archive exceeds the 1 GB size limit")
    with zipfile.ZipFile(path, "r") as archive:
        infos = archive.infolist()
        if len(infos) > 256 or sum(info.file_size for info in infos) > MAX_PROJECT_BYTES:
            raise ValueError("Project archive contains too much data")
        if any(info.file_size > MAX_TEXTURE_BYTES for info in infos):
            raise ValueError("A project texture exceeds the 512 MB limit")
        manifest_info = next((info for info in infos if info.filename == "project.json"), None)
        if manifest_info is None:
            raise ValueError("Project archive is missing project.json")
        if manifest_info.file_size > 2_000_000:
            raise ValueError("Project manifest is unexpectedly large")
        manifest = json.loads(archive.read("project.json"))
        if not isinstance(manifest, dict) or manifest.get("format") != "PBRForge" or manifest.get("version") != PROJECT_VERSION:
            raise ValueError("Unsupported or invalid PBRForge project")
        keys = manifest.get("maps")
        if (not isinstance(keys, list) or not keys or len(keys) > 128
                or any(not isinstance(key, str) for key in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError("Project manifest has an invalid map list")
        if "source" not in keys:
            raise ValueError("Project does not contain a source texture")
        for key in keys:
            if key != "source":
                _validate_key(key)
        arrays = {}
        for key in keys:
            member = f"textures/{key}.png"
            try:
                raw = archive.read(member)
            except KeyError as exc:
                raise ValueError(f"Project is missing texture: {key}") from exc
            with Image.open(io.BytesIO(raw)) as image:
                if image.width <= 0 or image.height <= 0 or image.width * image.height > MAX_TEXTURE_PIXELS:
                    raise ValueError(f"Project texture {key!r} has invalid dimensions")
                image.load()
                decoded = np.asarray(image)
                if image.mode in ("I;16", "I;16L", "I;16B") or (
                    image.mode == "I" and decoded.size and int(decoded.max()) > 255
                ):
                    arrays[key] = decoded.astype(np.uint16, copy=True)
                elif image.mode in ("L", "RGB", "RGBA"):
                    arrays[key] = np.asarray(image).copy()
                else:
                    arrays[key] = np.asarray(image.convert("RGBA" if "A" in image.getbands() else "RGB")).copy()
    source = arrays.pop("source")
    return source, arrays, manifest
