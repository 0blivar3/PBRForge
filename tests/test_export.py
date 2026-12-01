import numpy as np
from exporter.exporter import export_maps

def test_export_creates_textures_and_metadata(tmp_path):
    source = np.zeros((8, 8, 3), dtype=np.uint8)
    result = export_maps(tmp_path, "Stone", source, {"height": np.ones((8, 8), dtype=np.uint8)})
    assert (tmp_path / "Stone_Albedo.png").exists()
    assert (tmp_path / "Stone_Height.png").exists()
    assert (tmp_path / "MaterialInfo.json").exists()
    assert len(result) == 3


def test_export_rejects_path_traversal_and_duplicate_names(tmp_path):
    import pytest
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Material name"):
        export_maps(tmp_path, "../outside", source, {})
    with pytest.raises(ValueError, match="duplicate|collide"):
        export_maps(tmp_path, "Stone", source, {"Height": source, "height": source})


def test_export_overwrite_replaces_whole_package(tmp_path):
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    export_maps(tmp_path, "Stone", source, {})
    changed = np.full((2, 2, 3), 255, dtype=np.uint8)
    export_maps(tmp_path, "Stone", changed, {}, overwrite=True)
    from PIL import Image
    with Image.open(tmp_path / "Stone_Albedo.png") as image:
        assert np.asarray(image).min() == 255


def test_export_normal_convention_accepts_display_labels(tmp_path):
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    export_maps(tmp_path, "OpenGL", source, {}, normal_convention="OpenGL (Y+)")
    import json
    info = json.loads((tmp_path / "MaterialInfo.json").read_text(encoding="utf-8"))
    assert info["normal_convention"] == "opengl"
