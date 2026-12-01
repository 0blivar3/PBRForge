import os


def test_main_window_builds_and_closes_headlessly():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.main_window import MainWindow

    import numpy as np
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("PBRForge")
    assert window.preview_tabs.count() == 2
    assert window.preview_3d.mesh_combo.count() == 5
    window.normal_convention.setCurrentIndex(1)
    assert window.preview_3d.view.normal_y_sign == -1.0
    source = np.zeros((32, 48, 3), dtype=np.uint8)
    window.preview.set_images(source, source, tiled=True)
    resized = window.preview._display_size(np.zeros((1200, 1100, 3), dtype=np.uint8))
    assert max(resized.shape[:2]) == 1024
    window.preview.set_images(np.zeros((32, 48), dtype=np.uint16))
    window.close()
    app.processEvents()
