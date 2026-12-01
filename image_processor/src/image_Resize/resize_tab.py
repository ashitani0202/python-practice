from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog, QSpinBox, QFormLayout, QListWidget
)
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtCore import Qt
import os
from .image_resizer import resize_image

class ResizeTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_path = None
        self.image_paths = []
        self.save_dir = None
        self.setAcceptDrops(True)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        self.image_label = QLabel("画像をドラッグ＆ドロップ、またはフォルダから読み込んでください")
        self.image_label.setAlignment(Qt.AlignCenter)
        #self.image_label.setFixedSize(512, 256)
        layout.addWidget(self.image_label)

        self.load_folder_button = QPushButton("ダイアログで画像を読み込む")
        self.load_folder_button.clicked.connect(self.load_images)
        layout.addWidget(self.load_folder_button)

        self.image_list = QListWidget()
        layout.addWidget(self.image_list)
        
        self.drag_message = QLabel("")
        layout.addWidget(self.drag_message)

        form_layout = QFormLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(1, 10000)
        self.width_spin.setValue(512)
        form_layout.addRow("幅（px）:", self.width_spin)

        self.height_spin = QSpinBox()
        self.height_spin.setRange(1, 10000)
        self.height_spin.setValue(512)
        form_layout.addRow("高さ（px）:", self.height_spin)
        layout.addLayout(form_layout)

        self.save_dir_button = QPushButton("保存フォルダを選択")
        self.save_dir_button.clicked.connect(self.choose_save_dir)
        layout.addWidget(self.save_dir_button)

        self.resize_button = QPushButton("リサイズして保存")
        self.resize_button.clicked.connect(self.handle_resize)
        layout.addWidget(self.resize_button)

        self.message_label = QLabel("")
        layout.addWidget(self.message_label)

    def choose_save_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "保存先フォルダを選択")
        if dir_path:
            self.save_dir = dir_path
            self.message_label.setText(f"保存先フォルダ: {dir_path}")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            paths = [url.toLocalFile() for url in urls if os.path.isfile(url.toLocalFile())]
            if not paths:
                return
        
            self.image_paths = paths
            self. image_list.clear()
            for path in paths:
                self.image_list.addItem(os.path.basename(path))
            self.drag_message.setText(f"{len(paths)}件の画像をドラッグ＆ドロップで読み込めました")

    def load_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "画像ファイルを複数選択", "", "画像ファイル (*.png *.jpg *.bmp)"
        )
        if files:
            self.image_paths = files
            self.image_list.clear()
            for path in files:
                self.image_list.addItem(os.path.basename(path))
            self.message_label.setText(f"{len(files)} 件の画像を読み込みました")

    def handle_resize(self):
        if self.image_paths:
            self.batch_resize()
        elif self.image_path:
            self.resize_and_save()
        else:
            self.message_label.setText("画像を読み込んでください")

    def resize_and_save(self):
        w = self.width_spin.value()
        h = self.height_spin.value()

        try:
            new_path = resize_image(self.image_path, w, h, self.save_dir)
            self.message_label.setText(f"リサイズ完了: {os.path.basename(new_path)}")
        except Exception as e:
            self.message_label.setText(f"エラー: {str(e)}")

    def batch_resize(self):
        w = self.width_spin.value()
        h = self.height_spin.value()
        count = 0

        for path in self.image_paths:
            try:
                resize_image(path, w, h, self.save_dir)
                count += 1
            except Exception as e:
                print(f"スキップ: {path} エラー: {e}")

        self.message_label.setText(f"{count} 件の画像をリサイズしました")