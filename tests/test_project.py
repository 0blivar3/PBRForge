import numpy as np
from core.project import save_project, load_project

def test_project_roundtrip(tmp_path):
    source = np.zeros((8, 9, 3), dtype=np.uint8)
    height = np.full((8, 9), 127, dtype=np.uint8)
    path = tmp_path / "test.pbrforge"
    save_project(path, source, {"height": height}, "Test")
    loaded_source, maps, manifest = load_project(path)
    assert np.array_equal(source, loaded_source)
    assert np.array_equal(height, maps["height"])
    assert manifest["name"] == "Test"


def test_project_rejects_unsafe_map_names(tmp_path):
    import pytest
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Invalid or reserved"):
        save_project(tmp_path / "bad.pbrforge", source, {"../escape": source}, "Bad")


def test_project_preserves_float_unit_maps(tmp_path):
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    height = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)
    path = tmp_path / "float.pbrforge"
    save_project(path, source, {"height": height}, "Float")
    _, maps, _ = load_project(path)
    assert maps["height"][0, 1] in (127, 128)
    assert maps["height"][1, 0] == 255


def test_project_roundtrip_preserves_16bit_height(tmp_path):
    height = np.array([[0, 1024], [32768, 65535]], dtype=np.uint16)
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    path = tmp_path / "height16.pbrforge"
    save_project(path, source, {"height": height}, "Height16")
    _, maps, _ = load_project(path)
    assert maps["height"].dtype == np.uint16
    assert np.array_equal(maps["height"], height)
