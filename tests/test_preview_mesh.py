import numpy as np
import pytest
from preview.mesh import create_mesh


@pytest.mark.parametrize("name", ["plane", "cube", "sphere", "cylinder", "torus"])
def test_preview_mesh_is_valid_triangle_stream(name):
    mesh = create_mesh(name)
    assert mesh.ndim == 2 and mesh.shape[1] == 11
    assert mesh.shape[0] >= 6 and mesh.shape[0] % 3 == 0
    assert np.isfinite(mesh).all()
    normals = np.linalg.norm(mesh[:, 3:6], axis=1)
    tangents = np.linalg.norm(mesh[:, 8:11], axis=1)
    assert np.allclose(normals, 1.0, atol=1e-4)
    assert np.all(tangents > 0.5)


def test_unknown_preview_mesh_fails_clearly():
    with pytest.raises(ValueError, match="Unknown preview mesh"):
        create_mesh("teapot")


def test_shader_sources_are_present_and_use_glsl_330():
    from pathlib import Path
    shader_dir = Path("preview/shaders")
    vertex = (shader_dir / "pbr.vert").read_text(encoding="utf-8")
    fragment = (shader_dir / "pbr.frag").read_text(encoding="utf-8")
    assert vertex.startswith("#version 330 core")
    assert fragment.startswith("#version 330 core")
    assert "aTangent" in vertex and "vTBN" in vertex
    assert "distributionGGX" in fragment and "fresnelSchlick" in fragment


def test_preview_module_imports_with_declared_dependencies():
    from preview.preview_3d import PBRGLView, PBRPreviewPanel
    assert PBRGLView is not None
    assert PBRPreviewPanel is not None
