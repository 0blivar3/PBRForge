import numpy as np
import pytest
from preview.mesh import create_mesh


@pytest.mark.parametrize("name", ["plane", "cube", "sphere", "cylinder", "torus"])
def test_preview_mesh_is_valid_triangle_stream(name):
    mesh = create_mesh(name)
    assert mesh.ndim == 2 and mesh.shape[1] == 12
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
    assert "vec4 aTangent" in vertex and "vTBN" in vertex
    assert "uNormalYSign" in fragment
    assert "distributionGGX" in fragment and "fresnelSchlick" in fragment


def test_preview_module_imports_with_declared_dependencies():
    from preview.preview_3d import PBRGLView, PBRPreviewPanel
    assert PBRGLView is not None
    assert PBRPreviewPanel is not None



def test_cube_triangles_face_outward():
    mesh = create_mesh("cube").reshape(-1, 3, 12)
    for triangle in mesh:
        edge_a = triangle[1, :3] - triangle[0, :3]
        edge_b = triangle[2, :3] - triangle[0, :3]
        geometric = np.cross(edge_a, edge_b)
        expected = triangle[:, 3:6].mean(axis=0)
        assert np.dot(geometric, expected) > 0


def test_cylinder_has_closed_caps():
    mesh = create_mesh("cylinder")
    normals = mesh[:, 3:6]
    assert np.any(np.all(normals == np.array([0, 1, 0]), axis=1))
    assert np.any(np.all(normals == np.array([0, -1, 0]), axis=1))


def test_texture_conversion_rejects_two_channel_data():
    from preview.preview_3d import PBRGLView
    with pytest.raises(ValueError, match="Expected grayscale"):
        PBRGLView._as_rgba(np.zeros((4, 4, 2), dtype=np.uint8))


def test_plane_tangent_space_preserves_uv_handedness():
    mesh = create_mesh("plane")
    tangent = mesh[0, 8:11]
    handedness = mesh[0, 11]
    normal = mesh[0, 3:6]
    bitangent = np.cross(normal, tangent) * handedness
    assert np.dot(bitangent, np.array([0.0, 0.0, 1.0])) > 0.99


@pytest.mark.parametrize("name", ["plane", "cube", "sphere", "cylinder", "torus"])
def test_tangent_frames_are_orthonormal_and_consistent(name):
    mesh = create_mesh(name)
    normals = mesh[:, 3:6]
    tangents = mesh[:, 8:11]
    handedness = mesh[:, 11]
    assert np.allclose(np.sum(normals * tangents, axis=1), 0.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(tangents, axis=1), 1.0, atol=1e-4)
    assert np.all(np.isin(handedness, (-1.0, 1.0)))
    triangles = mesh.reshape(-1, 3, 12)
    for triangle in triangles:
        geometric = np.cross(triangle[1, :3] - triangle[0, :3],
                              triangle[2, :3] - triangle[0, :3])
        expected = triangle[:, 3:6].mean(axis=0)
        assert np.dot(geometric, expected) >= -1e-5
