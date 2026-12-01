import os


def test_main_window_builds_and_closes_headlessly():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("PBRForge")
    assert window.preview_tabs.count() == 2
    assert window.preview_3d.mesh_combo.count() == 5
    window.close()
    app.processEvents()
