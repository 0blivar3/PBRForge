from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from core.image_io import save_image

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}$")
_SAFE_MAP = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def export_maps(directory: str | Path, material_name: str, source: np.ndarray,
                maps: dict[str, np.ndarray], extension: str = "png",
                normal_convention: str = "opengl", overwrite: bool = False) -> list[Path]:
    directory = Path(directory)
    if not isinstance(material_name, str) or not _SAFE_NAME.fullmatch(material_name.strip()):
        raise ValueError("Material name must be 1–80 safe characters and cannot contain path separators")
    material_name = material_name.strip()
    if material_name.endswith((".", " ")) or material_name.split(".")[0].upper() in {
        "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10))
    }:
        raise ValueError("Material name is not valid on Windows filesystems")
    ext = extension.lower().lstrip(".")
    if ext not in ("png", "tga", "tif", "tiff"):
        raise ValueError("Export format must be PNG, TGA or TIFF")
    convention_input = str(normal_convention).strip().lower().replace("−", "-")
    if convention_input.startswith("opengl") or convention_input in ("gl", "y+"):
        convention = "opengl"
    elif convention_input.startswith("directx") or convention_input in ("dx", "y-"):
        convention = "directx"
    else:
        raise ValueError("Normal convention must be OpenGL or DirectX")
    payload = {"albedo": source}
    seen_names = {"albedo"}
    for key, array in maps.items():
        if (not isinstance(key, str) or not _SAFE_MAP.fullmatch(key)
                or key.casefold() in seen_names):
            raise ValueError(f"Invalid or duplicate texture map name: {key!r}")
        seen_names.add(key.casefold())
        payload[key] = array
    outputs = [directory / f"{material_name}_{key.title()}.{ext}" for key in payload]
    if len({path.name.casefold() for path in outputs}) != len(outputs):
        raise ValueError("Texture map names collide on case-insensitive filesystems")
    metadata_path = directory / "MaterialInfo.json"
    destinations = [*outputs, metadata_path]
    directory.mkdir(parents=True, exist_ok=True)
    conflicts = [path for path in destinations if path.exists()]
    if any(path.exists() and not path.is_file() for path in destinations):
        raise IsADirectoryError("An export destination exists but is not a regular file")
    if conflicts and not overwrite:
        raise FileExistsError("Existing files: " + ", ".join(path.name for path in conflicts))

    info = {
        "name": material_name,
        "format": "PBRForge Material Package",
        "normal_convention": convention,
        "textures": {key: output.name for key, output in zip(payload, outputs)},
        "notes": {
            "roughness": "Procedural estimate; artist review recommended.",
            "ao": "Approximate texture-space result, not scene-baked AO."
        }
    }
    staged, backup = [], []
    with tempfile.TemporaryDirectory(prefix=".pbrforge-export-", dir=directory) as temp:
        stage_dir = Path(temp) / "stage"
        backup_dir = Path(temp) / "backup"
        stage_dir.mkdir()
        backup_dir.mkdir()
        for (key, array), output in zip(payload.items(), outputs):
            staged_path = stage_dir / output.name
            save_image(staged_path, np.asarray(array))
            staged.append((staged_path, output))
        metadata_stage = stage_dir / metadata_path.name
        metadata_stage.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        staged.append((metadata_stage, metadata_path))
        committed = []
        try:
            for index, destination in enumerate(destinations):
                if destination.exists():
                    backup_path = backup_dir / f"{index}.bak"
                    os.replace(destination, backup_path)
                    backup.append((backup_path, destination))
            for stage_path, destination in staged:
                os.replace(stage_path, destination)
                committed.append(destination)
        except Exception:
            for destination in committed:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass
            for backup_path, destination in reversed(backup):
                if backup_path.exists():
                    os.replace(backup_path, destination)
            raise
    return destinations
