import os
from PIL import Image
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog,
    QVBoxLayout, QHBoxLayout, QCheckBox, QMessageBox, QLineEdit
)

class Image_aug(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("画像変換ツール - PySide6")
        self.setGeometry(100, 100, 500, 400)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout()

        # 入力ディレクトリ選択
        self.input_line = QLineEdit()
        input_btn = QPushButton("入力フォルダを選択")
        input_btn.clicked.connect(self.select_input_directory)
        layout.addWidget(QLabel("入力フォルダ"))
        layout.addWidget(self.input_line)
        layout.addWidget(input_btn)

        # 出力ディレクトリ選択
        self.output_line = QLineEdit()
        output_btn = QPushButton("出力フォルダを選択")
        output_btn.clicked.connect(self.select_output_directory)
        layout.addWidget(QLabel("出力フォルダ"))
        layout.addWidget(self.output_line)
        layout.addWidget(output_btn)

        # チェックボックス（処理内容）
        self.vertical_cb = QCheckBox("垂直反転")
        self.horizontal_cb = QCheckBox("水平反転")
        self.rotate90_cb = QCheckBox("90度回転")
        self.rotate180_cb = QCheckBox("180度回転")
        self.rotate270_cb = QCheckBox("270度回転")

        layout.addWidget(QLabel("変換内容を選択:"))
        for cb in [self.vertical_cb, self.horizontal_cb, self.rotate90_cb, self.rotate180_cb, self.rotate270_cb]:
            layout.addWidget(cb)

        # 実行ボタン
        run_btn = QPushButton("実行")
        run_btn.setStyleSheet("background-color: green; color: white; height: 30px;")
        run_btn.clicked.connect(self.process_images)
        layout.addWidget(run_btn)

        self.setLayout(layout)

    def select_input_directory(self):
        path = QFileDialog.getExistingDirectory(self, "入力フォルダを選択")
        if path:
            self.input_line.setText(path)

    def select_output_directory(self):
        path = QFileDialog.getExistingDirectory(self, "出力フォルダを選択")
        if path:
            self.output_line.setText(path)

    def process_images(self):
        input_dir = self.input_line.text()
        output_dir = self.output_line.text()

        if not input_dir or not output_dir:
            QMessageBox.warning(self, "エラー", "入力フォルダと出力フォルダを指定してください。")
            return

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        for filename in os.listdir(input_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.bmp')):
                image_path = os.path.join(input_dir, filename)
                image = Image.open(image_path)
                name, ext = os.path.splitext(filename)

                if self.vertical_cb.isChecked():
                    flipped = image.transpose(Image.FLIP_TOP_BOTTOM)
                    flipped.save(os.path.join(output_dir, f"val_{name}{ext}"))

                if self.horizontal_cb.isChecked():
                    flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
                    flipped.save(os.path.join(output_dir, f"hor_{name}{ext}"))

                if self.rotate90_cb.isChecked():
                    rotated = image.rotate(90, expand=True)
                    rotated.save(os.path.join(output_dir, f"{name}_90{ext}"))

                if self.rotate180_cb.isChecked():
                    rotated = image.rotate(180, expand=True)
                    rotated.save(os.path.join(output_dir, f"{name}_180{ext}"))

                if self.rotate270_cb.isChecked():
                    rotated = image.rotate(270, expand=True)
                    rotated.save(os.path.join(output_dir, f"{name}_270{ext}"))

        QMessageBox.information(self, "完了", "画像処理が完了しました。")
