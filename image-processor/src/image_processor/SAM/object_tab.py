from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QListWidget, QLabel,
    QCheckBox, QSpinBox, QHBoxLayout, QGroupBox, QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt
import os
from image_processor.SAM.image_label import ImageLabel
from image_processor.SAM.image_processor import paste_object_to_backgrounds
from image_processor.settings import DEFAULT_SAVE_DIR


class ObjectTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.save_dir = DEFAULT_SAVE_DIR
        self.bg_paths = []

        self.init_ui()
        self.build_layout()

    def init_ui(self):
        self.image_label = ImageLabel()
        self.filename_label = QLabel("ファイル名：なし")
        self.image_label.object_saved.connect(self.update_filename_label)

        self.bg_list = QListWidget()
        self.load_button = QPushButton("背景画像を追加")
        self.load_button.clicked.connect(self.load_backgrounds)

        self.save_dir_button = QPushButton("保存フォルダを選択")
        self.save_dir_button.clicked.connect(self.choose_save_dir)

        self.paste_button = QPushButton("すべてに貼り付け")
        self.paste_button.clicked.connect(self.paste_object_to_all)

        self.resize_checkbox = QCheckBox("サイズをランダムに変更する")
        self.augment_checkbox = QCheckBox("回転・ミラー反転（ランダム）")
        self.augment_checkbox.setChecked(True)

        self.coord_checkbox = QCheckBox("貼り付け位置を指定")
        self.originalcoord_checkbox = QCheckBox("元の物体の座標固定")

        self.paste_count_spinbox = QSpinBox()
        self.paste_count_spinbox.setRange(1, 1000)
        self.paste_count_spinbox.setValue(1)

        self.coord_labels_and_inputs = []
        self.x_min_input = self.add_coord_input("X最小:")
        self.x_max_input = self.add_coord_input("X最大:")
        self.y_min_input = self.add_coord_input("Y最小:")
        self.y_max_input = self.add_coord_input("Y最大:")

        self.coord_checkbox.stateChanged.connect(self.toggle_coord_inputs)
        
    def add_coord_input(self, label_text):
        label = QLabel(label_text)
        input_box = QSpinBox()
        input_box.setRange(0, 10000)
        self.coord_labels_and_inputs.append((label, input_box))
        return input_box

    def toggle_coord_inputs(self, state):
        state_value = state.value if hasattr(state, 'value') else state
        visible = state_value == Qt.Checked.value
        for label, input_box in self.coord_labels_and_inputs:
            label.setVisible(visible)
            input_box.setVisible(visible)

    def build_layout(self):
        main_layout = QHBoxLayout()
        image_layout = QVBoxLayout()
        control_layout = QVBoxLayout()

        image_layout.addWidget(self.filename_label)
        self.image_label.setFixedSize(512, 512)
        image_layout.addWidget(self.image_label)

        image_group = QGroupBox("画像操作")
        image_group.setLayout(image_layout)

        control_layout.addWidget(self.load_button)
        control_layout.addWidget(self.bg_list)
        control_layout.addWidget(self.save_dir_button)
        control_layout.addWidget(self.resize_checkbox)

        paste_count_layout = QHBoxLayout()
        paste_count_layout.addWidget(QLabel("貼り付け数:"))
        paste_count_layout.addWidget(self.paste_count_spinbox)
        control_layout.addLayout(paste_count_layout)

        control_layout.addWidget(self.coord_checkbox)
        control_layout.addWidget(self.originalcoord_checkbox)

        for label, input_box in self.coord_labels_and_inputs:
            control_layout.addWidget(label)
            control_layout.addWidget(input_box)

        control_layout.addWidget(self.augment_checkbox)
        control_layout.addWidget(self.paste_button)

        control_group = QGroupBox("操作設定")
        control_group.setLayout(control_layout)

        main_layout.addWidget(image_group)
        main_layout.addWidget(control_group)
        self.setLayout(main_layout)
        
        self.toggle_coord_inputs(self.coord_checkbox.checkState())

    def update_filename_label(self, path):
        self.filename_label.setText(f"ファイル名：{os.path.basename(path)}")

    def load_backgrounds(self):
        files, _ = QFileDialog.getOpenFileNames(self, "背景画像を選択", "", "Image Files (*.png *.jpg *.bmp)")
        if files:
            self.bg_paths = files
            self.bg_list.clear()
            for f in files:
                self.bg_list.addItem(os.path.basename(f))

    def choose_save_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "保存先フォルダを選択")
        if dir_path:
            self.save_dir = dir_path

    def paste_object_to_all(self):
        coord_range = {
            "x_min": self.x_min_input.value(),
            "x_max": self.x_max_input.value(),
            "y_min": self.y_min_input.value(),
            "y_max": self.y_max_input.value(),
        } if self.coord_checkbox.isChecked() else None

        fixed_pos = self.image_label.last_click_pos if self.originalcoord_checkbox.isChecked() else None

        try:
            paste_object_to_backgrounds(
                image_label=self.image_label,
                bg_paths=self.bg_paths,
                save_dir=self.save_dir,
                paste_count=self.paste_count_spinbox.value(),
                resize_enabled=self.resize_checkbox.isChecked(),
                augment_enabled=self.augment_checkbox.isChecked(),
                coord_range=coord_range,
                fixed_pos=fixed_pos
            )
        except ValueError as e:
            QMessageBox.warning(self,"エラー",f"貼り付け範囲が画像サイズに対して小さすぎます。\n\n詳細:\n{e}")