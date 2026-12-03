import sys
from PySide6.QtWidgets import QApplication 
from PySide6.QtGui import QIcon
from image_processor.main_gui import MainWindow
import ctypes

import os
import requests

url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
path = "models/sam_vit_h_4b8939.pth"

if not os.path.exists(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading SAM model weights...")
    r = requests.get(url, stream=True)
    r.raise_for_status()
    with open(path, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    print("Download complete.")



# アプリケーションを起動してメインウィンドウを表示する
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon("saikou.ico"))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
