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
