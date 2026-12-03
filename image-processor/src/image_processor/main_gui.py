from PySide6.QtWidgets import QMainWindow, QTabWidget
from PySide6.QtGui import QIcon
from image_processor.SAM.object_tab import ObjectTab
from image_processor.image_Resize.resize_tab import ResizeTab
from image_processor.image_Splitter.tab_splitter import SplitterTab
from image_processor.image_augmentation.aug import Image_aug

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM Object Transfer")
        self.setWindowIcon(QIcon("icon.ico"))
        self.resize(600, 600)

        self.tabs = QTabWidget(self)
        self.setCentralWidget(self.tabs)

        self.object_tab = ObjectTab(self)
        self.resize_tab = ResizeTab(self)
        self.tab_splitter = SplitterTab(self)
        self.Image_aug = Image_aug(self)

        self.tabs.addTab(self.object_tab, "物体抽出・貼り付け")
        self.tabs.addTab(self.resize_tab, "画像リサイズ")
        self.tabs.addTab(self.tab_splitter, "画像分割")
        self.tabs.addTab(self.Image_aug, "画像n増し")
