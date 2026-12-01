from __future__ import annotations

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class _TextureView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene):
        super().__init__(scene)
        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self._zoom = 1.0

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        factor = 1.18 if delta > 0 else 1 / 1.18
        if 0.05 <= self._zoom * factor <= 32:
            self.scale(factor, factor)
            self._zoom *= factor
        event.accept()

    def fit_image(self):
        self.resetTransform()
        self._zoom = 1.0
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = max(0.05, self.transform().m11())


class ImagePreview:
    """Image preview controller: channel inspection, comparisons and 3x3 tiling."""

    def __init__(self, parent):
        self.scene = QGraphicsScene(parent)
        self.view = _TextureView(self.scene)
        self.item = QGraphicsPixmapItem()
        self.scene.addItem(self.item)
        self.view.setSceneRect(0, 0, 1, 1)
        self.source = None
        self.result = None

    @staticmethod
    def _display_size(array: np.ndarray, limit: int = 1024) -> np.ndarray:
        arr = np.asarray(array)
        if arr.ndim not in (2, 3) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Preview expects a non-empty 2D/3D image; got {arr.shape}")
        if arr.ndim == 3 and arr.shape[2] not in (1, 3, 4):
            raise ValueError(f"Unsupported preview channel count: {arr.shape[2]}")
        if arr.dtype == np.uint16:
            arr = np.rint(arr.astype(np.float32) / 257.0).astype(np.uint8)
        elif np.issubdtype(arr.dtype, np.floating):
            if arr.size and float(arr.max()) <= 1.0:
                arr = np.clip(arr, 0.0, 1.0) * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        h, w = arr.shape[:2]
        scale = min(1.0, limit / max(h, w))
        if scale < 1.0:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            arr = np.asarray(Image.fromarray(arr).resize(size, Image.Resampling.LANCZOS))
        return np.ascontiguousarray(arr)

    @staticmethod
    def _rgb(array: np.ndarray) -> np.ndarray:
        arr = np.asarray(array)
        if arr.ndim == 2:
            return np.repeat(arr[..., None], 3, axis=2)
        if arr.shape[2] == 1:
            return np.repeat(arr, 3, axis=2)
        return arr[..., :3]

    @classmethod
    def _channel(cls, array: np.ndarray, channel: str) -> np.ndarray:
        arr = np.asarray(array)
        if channel == "RGB":
            return cls._rgb(arr)
        if channel == "Alpha":
            plane = arr[..., 3] if arr.ndim == 3 and arr.shape[2] == 4 else np.full(arr.shape[:2], 255, np.uint8)
        elif channel in ("R", "G", "B"):
            index = {"R": 0, "G": 1, "B": 2}[channel]
            if arr.ndim == 2:
                plane = arr
            else:
                plane = arr[..., min(index, arr.shape[2] - 1)]
        else:
            raise ValueError(f"Unknown channel: {channel}")
        return np.repeat(plane[..., None], 3, axis=2)

    def set_images(self, source, result=None, channel="RGB", comparison="Result", tiled=False):
        self.source = source
        self.result = result
        if result is None:
            shown = source
        elif comparison == "Source":
            shown = source
        elif comparison == "Side by side":
            before = self._display_size(self._rgb(source))
            after = self._display_size(self._rgb(result))
            height = max(before.shape[0], after.shape[0])
            width = max(before.shape[1], after.shape[1])
            before = np.asarray(Image.fromarray(before).resize((width, height), Image.Resampling.LANCZOS))
            after = np.asarray(Image.fromarray(after).resize((width, height), Image.Resampling.LANCZOS))
            divider = np.full((height, 4, 3), 230, dtype=np.uint8)
            shown = np.concatenate((before, divider, after), axis=1)
        else:
            shown = result

        shown = self._display_size(shown)
        shown = self._channel(shown, channel)
        if tiled:
            shown = np.tile(shown, (3, 3, 1))
        shown = np.ascontiguousarray(shown)
        h, w, _ = shown.shape
        image = QImage(shown.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        self.item.setPixmap(QPixmap.fromImage(image))
        self.scene.setSceneRect(self.item.boundingRect())
        self.view.fit_image()

    def fit(self):
        self.view.fit_image()
