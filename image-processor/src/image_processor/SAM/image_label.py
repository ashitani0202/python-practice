from PySide6.QtWidgets import QLabel
from PySide6.QtGui import QPixmap, QPainter, QImage, QMouseEvent, QWheelEvent
from PySide6.QtCore import Qt, QPoint, Signal
import cv2
import numpy as np
import torch
import os
from segment_anything import sam_model_registry, SamPredictor

MODEL_PATH = os.path.join("models", "sam_vit_h_4b8939.pth")
MAX_DISPLAY_SIZE = (512, 512)

class ImageLabel(QLabel):
    object_saved = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)

        self.image_path = None
        self.original_image = None
        self.resized_image = None
        self.mask_overlay = None
        self.mask_resized = None
        self._base_pixmap = None
        self.resize_ratio = 1.0
        self.zoom_factor = 1.0
        self.offset = QPoint(0, 0)
        self.last_click_pos = None

        self._init_sam()

    def _init_sam(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"SAM model loaded on: {device}")
        sam = sam_model_registry["vit_h"](checkpoint=MODEL_PATH)
        sam.to(device)
        self.predictor = SamPredictor(sam)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.mask_overlay = None
        self.mask_resized = None
        if event.mimeData().hasUrls():
            file_path = event.mimeData().urls()[0].toLocalFile()
            self.object_saved.emit(file_path)
            self.set_image(file_path)

    def set_image(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return
        self.image_path = image_path
        self.original_image = image

        h, w = image.shape[:2]
        ratio = min(MAX_DISPLAY_SIZE[0] / w, MAX_DISPLAY_SIZE[1] / h, 1.0)
        self.resize_ratio = ratio
        resized = cv2.resize(image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA)
        self.resized_image = resized

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, resized.shape[1], resized.shape[0], resized.shape[1] * 3, QImage.Format_RGB888)
        self._base_pixmap = QPixmap.fromImage(qimage)
        self.update_zoom()

    def update_zoom(self):
        if self._base_pixmap:
            scaled_pixmap = self._base_pixmap.scaled(
                self._base_pixmap.size() * self.zoom_factor,
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.scaled_pixmap = scaled_pixmap
            self.setPixmap(scaled_pixmap)
            self.setFixedSize(scaled_pixmap.size())

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        self.zoom_factor += 0.1 if delta > 0 else -0.1
        self.zoom_factor = max(1.0, min(2.0, self.zoom_factor))
        self.update_zoom()

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton and self._base_pixmap:
            x = int(event.position().x() / self.zoom_factor)
            y = int(event.position().y() / self.zoom_factor)
            self.last_click_pos = (x, y)
            self.detect_object(x, y)
            self.zoom_factor = 1.0
            self.update_zoom()

    def detect_object(self, x, y):
        if self.resized_image is None:
            return
        self.predictor.set_image(self.resized_image)
        input_point = np.array([[x, y]])
        input_label = np.array([1])
        masks, _, _ = self.predictor.predict(
            point_coords=input_point, point_labels=input_label)
        mask = masks[0].astype(np.uint8) * 255
        h, w = self.original_image.shape[:2]
        self.mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        self.mask_overlay = self.create_overlay(self.resized_image, mask)
        self.update()

    def create_overlay(self, image, mask):
        h, w = mask.shape
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimage = QImage(image_rgb.data, w, h, w * 3, QImage.Format_RGB888)

        overlay = QImage(w, h, QImage.Format_ARGB32)
        overlay.fill(Qt.transparent)

        for y in range(h):
            for x in range(w):
                if mask[y, x] > 0:
                    overlay.setPixelColor(x, y, Qt.red)

        pixmap = QPixmap.fromImage(qimage)
        painter = QPainter(pixmap)
        painter.setOpacity(0.5)
        painter.drawImage(0, 0, overlay)
        painter.end()
        return pixmap

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.mask_overlay:
            painter = QPainter(self)
            scaled_overlay = self.mask_overlay.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter.drawPixmap(0, 0, scaled_overlay)

    def get_original_masked_object(self):
        if self.image_path is None or self.mask_resized is None:
            return None
        image = cv2.imread(self.image_path)
        mask = self.mask_resized
        if image is None or mask is None:
            return None
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x_min, x_max = np.min(xs), np.max(xs)
        y_min, y_max = np.min(ys), np.max(ys)

        cropped_image = image[y_min:y_max+1, x_min:x_max+1]
        cropped_mask = mask[y_min:y_max+1, x_min:x_max+1]
        b, g, r = cv2.split(cropped_image)
        alpha = cropped_mask
        rgba = cv2.merge((b, g, r, alpha))
        return rgba, cropped_mask, mask