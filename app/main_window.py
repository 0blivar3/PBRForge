from __future__ import annotations
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QFileDialog, QMessageBox, QSplitter, QComboBox, QSlider,
    QStatusBar, QProgressBar, QInputDialog, QCheckBox, QGroupBox,
    QFormLayout, QScrollArea, QGraphicsPixmapItem, QTabWidget
)
from app.preview import ImagePreview
from preview.preview_3d import PBRPreviewPanel
from core.history import MapHistory
from core.image_io import load_image
from core.project import save_project, load_project
from exporter.exporter import export_maps
from workers.generation_worker import GenerationWorker


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PBRForge — Material Creation Studio")
        self.resize(1500, 940)
        self.source = None
        self.source_path = None
        self.maps: dict[str, np.ndarray] = {}
        self.current_map = "source"
        self.normal_map_convention = None
        self._generation_normal_convention = "opengl"
        self._thread = self._worker = None
        self._closing = False
        self._file_actions = {}
        self._generate_buttons = []
        self.history = MapHistory(limit=20)
        self._build_ui()
        self._build_menu()
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready — import a texture to create a material")
        self._update_history_actions()

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.map_list = QListWidget()
        self.map_list.addItems(["Source / Albedo", "Height", "Normal", "Roughness"])
        self.map_list.currentRowChanged.connect(self._select_map)
        self.map_list.setMinimumWidth(155)
        splitter.addWidget(self.map_list)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        toolbar = QHBoxLayout()
        self.preview_title = QLabel("2D Texture Preview")
        self.preview_title.setStyleSheet("font-size: 14pt; font-weight: 600;")
        toolbar.addWidget(self.preview_title)
        toolbar.addStretch()
        self.channel_combo = QComboBox()
        self.channel_combo.addItems(["RGB", "R", "G", "B", "Alpha"])
        self.channel_combo.currentTextChanged.connect(self._refresh_preview)
        toolbar.addWidget(QLabel("Channel"))
        toolbar.addWidget(self.channel_combo)
        self.compare_combo = QComboBox()
        self.compare_combo.addItems(["Result", "Source", "Side by side"])
        self.compare_combo.currentTextChanged.connect(self._refresh_preview)
        toolbar.addWidget(QLabel("Compare"))
        toolbar.addWidget(self.compare_combo)
        self.tile_check = QCheckBox("3×3 tiling")
        self.tile_check.toggled.connect(self._refresh_preview)
        toolbar.addWidget(self.tile_check)
        fit = QPushButton("Fit")
        fit.clicked.connect(self._fit_preview)
        toolbar.addWidget(fit)
        center_layout.addLayout(toolbar)
        self.preview_tabs = QTabWidget()
        self.preview = ImagePreview(center)
        self.preview_tabs.addTab(self.preview.view, "2D Preview")
        self.preview_3d = PBRPreviewPanel(center)
        self.preview_tabs.addTab(self.preview_3d, "3D Material")
        self.preview_tabs.currentChanged.connect(self._on_preview_tab_changed)
        center_layout.addWidget(self.preview_tabs, 1)
        self.info_label = QLabel("No texture loaded")
        self.info_label.setObjectName("muted")
        center_layout.addWidget(self.info_label)
        splitter.addWidget(center)

        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.addWidget(QLabel("Texture generation"))

        height_group = QGroupBox("Height map")
        height_form = QFormLayout(height_group)
        self.height_method = QComboBox()
        self.height_method.addItems(["luminance", "grayscale", "edges", "combined"])
        height_form.addRow("Method", self.height_method)
        self.height_contrast = self._add_slider(height_form, "Contrast", 0, 300, 100, 100)
        self.height_brightness = self._add_slider(height_form, "Brightness", -100, 100, 0, 100)
        self.height_detail = self._add_slider(height_form, "Detail", 0, 200, 0, 100)
        self.height_blur = self._add_slider(height_form, "Blur", 0, 100, 0, 10)
        self.height_invert = QCheckBox("Invert height")
        height_form.addRow(self.height_invert)
        panel_layout.addWidget(height_group)

        normal_group = QGroupBox("Normal map")
        normal_form = QFormLayout(normal_group)
        self.normal_strength = self._add_slider(normal_form, "Strength", 1, 200, 40, 10)
        self.normal_blur = self._add_slider(normal_form, "Pre-blur", 0, 100, 0, 10)
        self.normal_convention = QComboBox()
        self.normal_convention.addItems(["OpenGL (Y+)", "DirectX (Y−)"])
        self.normal_convention.currentIndexChanged.connect(lambda _index: self._sync_3d_preview())
        normal_form.addRow("Convention", self.normal_convention)
        self.use_height = QCheckBox("Use generated Height map")
        self.use_height.setChecked(True)
        normal_form.addRow(self.use_height)
        panel_layout.addWidget(normal_group)

        rough_group = QGroupBox("Roughness map")
        rough_form = QFormLayout(rough_group)
        self.rough_method = QComboBox()
        self.rough_method.addItems(["detail", "brightness", "local_contrast"])
        rough_form.addRow("Method", self.rough_method)
        self.rough_contrast = self._add_slider(rough_form, "Contrast", 0, 300, 100, 100)
        self.rough_brightness = self._add_slider(rough_form, "Brightness", -100, 100, 0, 100)
        self.rough_detail = self._add_slider(rough_form, "Detail", 0, 200, 50, 100)
        self.rough_blur = self._add_slider(rough_form, "Blur", 0, 100, 0, 10)
        self.rough_gamma = self._add_slider(rough_form, "Gamma", 10, 300, 100, 100)
        self.rough_invert = QCheckBox("Invert roughness")
        rough_form.addRow(self.rough_invert)
        panel_layout.addWidget(rough_group)

        for label, map_key in [("Generate Height", "height"), ("Generate Normal", "normal"),
                               ("Generate Roughness", "roughness")]:
            button = QPushButton(label)
            button.setMinimumHeight(36)
            button.clicked.connect(lambda checked=False, key=map_key: self._generate(key))
            panel_layout.addWidget(button)
            self._generate_buttons.append(button)
        panel_layout.addStretch()
        panel_scroll = QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setWidget(panel)
        panel_scroll.setMinimumWidth(310)
        splitter.addWidget(panel_scroll)
        splitter.setSizes([170, 900, 360])
        layout.addWidget(splitter, 1)

        bottom = QHBoxLayout()
        self.operation = QLabel("Idle")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(180)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        bottom.addWidget(self.operation)
        bottom.addStretch()
        bottom.addWidget(self.progress)
        layout.addLayout(bottom)
        self.setCentralWidget(root)

    @staticmethod
    def _add_slider(form, label, low, high, value, divisor):
        wrapper = QWidget()
        row = QHBoxLayout(wrapper)
        row.setContentsMargins(0, 0, 0, 0)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        value_label = QLabel(f"{value / divisor:g}")
        value_label.setMinimumWidth(38)
        slider.valueChanged.connect(lambda v, out=value_label, div=divisor: out.setText(f"{v / div:g}"))
        row.addWidget(slider, 1)
        row.addWidget(value_label)
        form.addRow(label, wrapper)
        return slider

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")
        for label, callback in [("Import Texture…", self._import_image),
                                ("Open Project…", self._open_project),
                                ("Save Project…", self._save_project),
                                ("Export Material…", self._export)]:
            action = QAction(label, self)
            action.triggered.connect(callback)
            file_menu.addAction(action)
            self._file_actions[label] = action
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        edit_menu = self.menuBar().addMenu("Edit")
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self._undo)
        edit_menu.addAction(self.undo_action)
        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self.redo_action.triggered.connect(self._redo)
        edit_menu.addAction(self.redo_action)

    def _import_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import source texture", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.tga *.webp)")
        if not path:
            return
        try:
            source_path = Path(path)
            file_size = source_path.stat().st_size
            image = load_image(source_path)
            self.source, self.source_path, self.maps = image, source_path, {}
            self.normal_map_convention = None
            self.history.reset(self.maps, {"normal_convention": None})
            self.map_list.setCurrentRow(0)
            self._update_history_actions()
            self._refresh_preview()
            h, w = image.shape[:2]
            self.info_label.setText(f"{w} × {h} px   •   {file_size / 1024:.1f} KB")
            self.statusBar().showMessage(f"Loaded {Path(path).name}")
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))

    def _select_map(self, row):
        keys = ["source", "height", "normal", "roughness"]
        if 0 <= row < len(keys):
            self.current_map = keys[row]
            self._refresh_preview()

    def _on_preview_tab_changed(self, index):
        if index == 1:
            self._sync_3d_preview()

    def _sync_3d_preview(self):
        convention = self.normal_map_convention
        if "normal" not in self.maps or convention not in ("opengl", "directx"):
            convention = "directx" if self.normal_convention.currentIndex() == 1 else "opengl"
        self.preview_3d.set_material(self.maps, self.source, convention)

    def _refresh_preview(self, *_):
        self._sync_3d_preview()
        if self.source is None:
            return
        result = self.source if self.current_map == "source" else self.maps.get(self.current_map)
        if result is None:
            self.preview_title.setText(f"2D Texture Preview — {self.current_map.title()} (not generated)")
            self.preview.scene.clear()
            self.preview.item = None
            self.info_label.setText(f"{self.current_map.title()} map has not been generated")
            return
        if self.preview.item is None:
            self.preview.item = QGraphicsPixmapItem()
            self.preview.scene.addItem(self.preview.item)
        self.preview_title.setText(f"2D Texture Preview — {self.current_map.title()}")
        comparison = self.compare_combo.currentText() if self.current_map != "source" else "Result"
        self.preview.set_images(self.source, result, self.channel_combo.currentText(),
                                comparison, self.tile_check.isChecked())
        h, w = result.shape[:2]
        self.info_label.setText(f"{w} × {h} px   •   {result.dtype}   •   {self.current_map.title()}")

    def _fit_preview(self):
        self.preview.fit()

    def _generate(self, map_name):
        if self.source is None:
            QMessageBox.information(self, "No source", "Import a source texture first.")
            return
        if self._thread is not None:
            return
        if map_name == "height":
            params = {
                "method": self.height_method.currentText(),
                "contrast": self.height_contrast.value() / 100.0,
                "brightness": self.height_brightness.value() / 100.0,
                "detail": self.height_detail.value() / 100.0,
                "blur": self.height_blur.value() / 10.0,
                "invert": self.height_invert.isChecked(),
            }
        elif map_name == "normal":
            self._generation_normal_convention = "opengl" if self.normal_convention.currentIndex() == 0 else "directx"
            params = {
                "strength": self.normal_strength.value() / 10.0,
                "blur": self.normal_blur.value() / 10.0,
                "convention": "opengl" if self.normal_convention.currentIndex() == 0 else "directx",
            }
            if self.use_height.isChecked() and "height" in self.maps:
                params["height_map"] = self.maps["height"]
        else:
            params = {
                "method": self.rough_method.currentText(),
                "contrast": self.rough_contrast.value() / 100.0,
                "brightness": self.rough_brightness.value() / 100.0,
                "detail": self.rough_detail.value() / 100.0,
                "blur": self.rough_blur.value() / 10.0,
                "gamma": self.rough_gamma.value() / 100.0,
                "invert": self.rough_invert.isChecked(),
            }
        source_snapshot = self.source.copy()
        if "height_map" in params:
            params["height_map"] = np.array(params["height_map"], copy=True)
        self._set_generation_busy(True)
        self._thread = QThread(self)
        self._worker = GenerationWorker(source_snapshot, map_name, params)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._generation_done)
        self._worker.failed.connect(self._generation_failed)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.failed.connect(self._worker.deleteLater)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_worker)
        self.progress.setRange(0, 0)
        self.operation.setText(f"Generating {map_name}…")
        self._thread.start()

    def _generation_done(self, name, result):
        if self._closing:
            return
        self.maps[name] = result
        if name == "normal":
            self.normal_map_convention = self._generation_normal_convention
        self.history.record(self.maps, {"normal_convention": self.normal_map_convention})
        self._update_history_actions()
        self.map_list.setCurrentRow({"height": 1, "normal": 2, "roughness": 3}[name])
        self._refresh_preview()
        self.operation.setText(f"{name.title()} generated")
        self.statusBar().showMessage(f"{name.title()} map generated successfully")

    def _generation_failed(self, message):
        if self._closing:
            return
        self.operation.setText("Generation failed")
        QMessageBox.critical(self, "Generation failed", message)

    def _set_generation_busy(self, busy: bool):
        for action in self._file_actions.values():
            action.setEnabled(not busy)
        for button in self._generate_buttons:
            button.setEnabled(not busy)
        self.map_list.setEnabled(not busy)
        if hasattr(self, "undo_action"):
            if busy:
                self.undo_action.setEnabled(False)
                self.redo_action.setEnabled(False)
            else:
                self._update_history_actions()

    def _cleanup_worker(self):
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self._worker = self._thread = None
        self._set_generation_busy(False)

    def _collect_settings(self) -> dict:
        return {
            "height": {
                "method": self.height_method.currentText(),
                "contrast": self.height_contrast.value(),
                "brightness": self.height_brightness.value(),
                "detail": self.height_detail.value(),
                "blur": self.height_blur.value(),
                "invert": self.height_invert.isChecked(),
            },
            "normal": {
                "strength": self.normal_strength.value(),
                "blur": self.normal_blur.value(),
                "convention": self.normal_convention.currentIndex(),
                "use_height": self.use_height.isChecked(),
            },
            "normal_map_convention": self.normal_map_convention,
            "roughness": {
                "method": self.rough_method.currentText(),
                "contrast": self.rough_contrast.value(),
                "brightness": self.rough_brightness.value(),
                "detail": self.rough_detail.value(),
                "blur": self.rough_blur.value(),
                "gamma": self.rough_gamma.value(),
                "invert": self.rough_invert.isChecked(),
            },
            "preview": {
                "mesh": self.preview_3d.mesh_combo.currentText(),
                "mode": self.preview_3d.mode_combo.currentIndex(),
                "tiling": self.preview_3d.tiling.value(),
                "normal": self.preview_3d.normal.value(),
                "roughness": self.preview_3d.rough.value(),
                "metallic": self.preview_3d.metal.value(),
                "light": self.preview_3d.light.value(),
            },
        }

    def _apply_settings(self, settings: dict) -> None:
        if not isinstance(settings, dict):
            return

        def apply_group(name, combos, sliders, checks):
            group = settings.get(name, {})
            if not isinstance(group, dict):
                return
            for key, widget in combos.items():
                value = group.get(key)
                if isinstance(value, str):
                    index = widget.findText(value)
                    if index >= 0:
                        widget.setCurrentIndex(index)
                elif isinstance(value, int) and not isinstance(value, bool):
                    if 0 <= value < widget.count():
                        widget.setCurrentIndex(value)
            for key, widget in sliders.items():
                value = group.get(key)
                if isinstance(value, (int, float)) and np.isfinite(value):
                    widget.setValue(int(value))
            for key, widget in checks.items():
                value = group.get(key)
                if isinstance(value, bool):
                    widget.setChecked(value)

        apply_group("height", {"method": self.height_method}, {
            "contrast": self.height_contrast, "brightness": self.height_brightness,
            "detail": self.height_detail, "blur": self.height_blur,
        }, {"invert": self.height_invert})
        apply_group("normal", {"convention": self.normal_convention}, {
            "strength": self.normal_strength, "blur": self.normal_blur,
        }, {"use_height": self.use_height})
        stored_convention = settings.get("normal_map_convention")
        self.normal_map_convention = (
            stored_convention
            if "normal" in self.maps and stored_convention in ("opengl", "directx")
            else None
        )
        apply_group("roughness", {"method": self.rough_method}, {
            "contrast": self.rough_contrast, "brightness": self.rough_brightness,
            "detail": self.rough_detail, "blur": self.rough_blur, "gamma": self.rough_gamma,
        }, {"invert": self.rough_invert})
        preview = settings.get("preview", {})
        if isinstance(preview, dict):
            mesh = preview.get("mesh")
            if isinstance(mesh, str):
                index = self.preview_3d.mesh_combo.findText(mesh)
                if index >= 0:
                    self.preview_3d.mesh_combo.setCurrentIndex(index)
            mode = preview.get("mode")
            if isinstance(mode, int) and 0 <= mode < self.preview_3d.mode_combo.count():
                self.preview_3d.mode_combo.setCurrentIndex(mode)
            for key, slider in (
                ("tiling", self.preview_3d.tiling), ("normal", self.preview_3d.normal),
                ("roughness", self.preview_3d.rough), ("metallic", self.preview_3d.metal),
                ("light", self.preview_3d.light),
            ):
                value = preview.get(key)
                if isinstance(value, (int, float)) and np.isfinite(value):
                    slider.setValue(int(value))

    def closeEvent(self, event):
        self._closing = True
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()
        self.preview_3d.view.cleanup()
        event.accept()

    def _restore_history(self, state):
        self.maps = state
        self.normal_map_convention = self.history.current_metadata.get("normal_convention")
        self._update_history_actions()
        self._refresh_preview()
        self.operation.setText("History state restored")
        self.statusBar().showMessage("Texture map history restored")

    def _undo(self):
        if self.history.can_undo:
            self._restore_history(self.history.undo())

    def _redo(self):
        if self.history.can_redo:
            self._restore_history(self.history.redo())

    def _update_history_actions(self):
        if hasattr(self, "undo_action"):
            idle = self._thread is None
            self.undo_action.setEnabled(idle and self.history.can_undo)
            self.redo_action.setEnabled(idle and self.history.can_redo)

    def _save_project(self):
        if self.source is None:
            QMessageBox.information(self, "No project", "Import a texture first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PBRForge project",
            "Material.pbrforge", "PBRForge Project (*.pbrforge)")
        if not path:
            return
        if not path.lower().endswith(".pbrforge"):
            path += ".pbrforge"
        try:
            save_project(path, self.source, self.maps, Path(path).stem,
                         settings=self._collect_settings())
            self.statusBar().showMessage(f"Project saved: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open PBRForge project", "",
            "PBRForge Project (*.pbrforge)")
        if not path:
            return
        try:
            source, maps, manifest = load_project(path)
            self.source, self.maps = source, maps
            self._apply_settings(manifest.get("settings", {}))
            self.source_path = None
            self.history.reset(self.maps, {"normal_convention": self.normal_map_convention})
            self._update_history_actions()
            self.map_list.setCurrentRow(0)
            self._refresh_preview()
            h, w = source.shape[:2]
            self.info_label.setText(f"{w} × {h} px   •   {manifest.get('name', 'Material')}")
            self.statusBar().showMessage(f"Opened project: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Open failed", str(exc))

    def _export(self):
        if self.source is None:
            QMessageBox.information(self, "No material", "Import a texture first.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Choose export directory")
        if not directory:
            return
        name, ok = QInputDialog.getText(self, "Material name", "Name:", text="Material")
        if not ok or not name.strip():
            return
        try:
            export_convention = (
                self.normal_map_convention
                if "normal" in self.maps and self.normal_map_convention in ("opengl", "directx")
                else self.normal_convention.currentText()
            )
            files = export_maps(directory, name.strip(), self.source, self.maps,
                                normal_convention=export_convention)
            QMessageBox.information(self, "Export complete",
                                    f"Exported {len(files)} files to:\n{directory}")
        except FileExistsError as exc:
            answer = QMessageBox.question(self, "Files already exist",
                f"{exc}\nOverwrite existing material files?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if answer == QMessageBox.StandardButton.Yes:
                try:
                    files = export_maps(directory, name.strip(), self.source, self.maps,
                        normal_convention=export_convention, overwrite=True)
                    QMessageBox.information(self, "Export complete", f"Exported {len(files)} files.")
                except Exception as retry_exc:
                    QMessageBox.critical(self, "Export failed", str(retry_exc))
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
