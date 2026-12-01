import numpy as np

from core.image_io import load_image, save_image, to_gray


def test_image_io_preserves_16bit_grayscale(tmp_path):
    image = np.array([[0, 1024], [32768, 65535]], dtype=np.uint16)
    path = tmp_path / "height16.png"
    save_image(path, image)
    loaded = load_image(path)
    assert loaded.dtype == np.uint16
    assert loaded.ndim == 2
    assert np.allclose(to_gray(loaded), image / 65535.0, atol=1e-6)


def test_to_gray_accepts_float_unit_images():
    image = np.array([[0.0, 0.5], [0.75, 1.0]], dtype=np.float32)
    assert np.allclose(to_gray(image), image)
