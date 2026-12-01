import os
from PySide6.QtWidgets import (
    QMessageBox
)
from PIL import Image


def split_image(self, file_path):
    img = Image.open(file_path)
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    save_dir = os.path.join(os.path.dirname(file_path), f"{file_name}_splits")
    os.makedirs(save_dir, exist_ok=True)

    width, height = img.size

    if self.radio2.isChecked():
        upper = img.crop((0, 0, width, height // 2))
        lower = img.crop((0, height // 2, width, height))
        upper.save(os.path.join(save_dir, f"{file_name}_top.jpg"))
        lower.save(os.path.join(save_dir, f"{file_name}_bottom.jpg"))
        QMessageBox.information(self, "完了", f"2分割画像を保存しました\n{save_dir}")
    else:
        w2, h2 = width // 2, height // 2
        img.crop((0, 0, w2, h2)).save(os.path.join(save_dir, f"{file_name}_1.jpg"))
        img.crop((w2, 0, width, h2)).save(os.path.join(save_dir, f"{file_name}_2.jpg"))
        img.crop((0, h2, w2, height)).save(os.path.join(save_dir, f"{file_name}_3.jpg"))
        img.crop((w2, h2, width, height)).save(os.path.join(save_dir, f"{file_name}_4.jpg"))
        QMessageBox.information(self, "完了", f"4分割画像を保存しました\n{save_dir}")
