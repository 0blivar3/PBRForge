import numpy as np
from generators.height import generate_height
from generators.normal import generate_normal
from generators.roughness import generate_roughness

def test_height_preserves_dimensions_and_range():
    source = np.zeros((32, 48, 3), dtype=np.uint8)
    source[:, 24:] = 255
    result = generate_height(source)
    assert result.shape == (32, 48) and result.dtype == np.uint8
    assert result.min() == 0 and result.max() == 255

def test_flat_height_produces_neutral_normal():
    height = np.full((32, 32), 127, dtype=np.uint8)
    result = generate_normal(height)
    assert result.shape == (32, 32, 3)
    assert np.all(result[..., 0] == 128)
    assert np.all(result[..., 1] == 128)
    assert np.all(result[..., 2] == 255)

def test_directx_flips_green_channel():
    y, x = np.mgrid[0:32, 0:32]
    height = np.asarray(y * 8, dtype=np.uint8)
    gl = generate_normal(height, convention="opengl")
    dx = generate_normal(height, convention="directx")
    assert np.allclose(gl[..., 1].astype(int) + dx[..., 1].astype(int), 256, atol=1)

def test_roughness_is_grayscale():
    source = np.random.default_rng(4).integers(0, 256, (24, 24, 3), dtype=np.uint8)
    result = generate_roughness(source)
    assert result.shape == (24, 24) and result.dtype == np.uint8


def test_generators_handle_single_pixel_dimensions():
    source = np.array([[127]], dtype=np.uint8)
    height = generate_height(source, method="edges")
    normal = generate_normal(height, blur=1.0)
    roughness = generate_roughness(source, blur=1.0)
    assert height.shape == (1, 1)
    assert normal.shape == (1, 1, 3)
    assert roughness.shape == (1, 1)


def test_normal_float_height_uses_unit_range():
    height = np.tile(np.linspace(0.0, 1.0, 8, dtype=np.float32), (8, 1))
    normal = generate_normal(height, strength=1.0)
    assert normal.shape == (8, 8, 3)
    assert np.all(normal[..., 0] < 128)


def test_generators_reject_non_finite_input():
    with np.testing.assert_raises(ValueError):
        generate_height(np.array([[np.nan]], dtype=np.float32))


def test_blur_cpu_fallback_handles_thin_images(monkeypatch):
    import generators.height as height_module
    monkeypatch.setattr(height_module, "cv2", None)
    image = np.arange(5, dtype=np.float32).reshape(1, 5)
    blurred = height_module._blur(image, 1.0)
    assert blurred.shape == image.shape
    assert np.isfinite(blurred).all()
