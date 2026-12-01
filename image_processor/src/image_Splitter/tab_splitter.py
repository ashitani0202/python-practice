from PySide6.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QHBoxLayout, QGroupBox, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QRadioButton, QCheckBox, QButtonGroup, QRadioButton, QComboBox, QFrame, QStackedWidget, QLineEdit,
    QSpinBox, QPushButton
)
from PySide6.QtGui import QDragEnterEvent, QDropEvent,QPixmap, QPainter, QPen, QFont
from PySide6.QtCore import Qt, QRect
import sys

class SplitterTab(QWidget):
    def __init__(self, parent=None):
        super().__init__()
        self.setWindowTitle("画像切り取りサンプル")
        
        self.font = QFont("Meiryo UI", 16)
        self.Left_layout()
        self.Right_layout()
        
        main_layout = QHBoxLayout()
        main_layout.addWidget(self.left_group)
        main_layout.addLayout(self.right_layout)
        
        self.setLayout(main_layout)
        
    # 左側のレイアウト
    def Left_layout(self):
        self.left_group = QGroupBox("切り取り画像")
        image_label = QLabel("画像表示")
        image_label.setPixmap(QPixmap("sample.bmp"))
        
        left_layout = QVBoxLayout()
        left_layout.addWidget(image_label)
        
        self.left_group.setLayout(left_layout)
    
    # 右側のレイアウト    
    def Right_layout(self):
        self.right_layout = QVBoxLayout()
        self.right_layout.addWidget(self.One_Right_groupbox())
        self.right_layout.addWidget(self.Two_Right_groupbox())
        self.right_layout.addWidget(self.three_right_groupbox())        

    # 右側1つ目のグループボックス    
    def One_Right_groupbox(self):
        one_right_group = QGroupBox("切り取り数字選択")
        
        grid_radio = QRadioButton("グリッド分割")
        grid_radio.setChecked(True)
        size_radio = QRadioButton("サイズ分割")

        mode_layout = QHBoxLayout()
        mode_layout.addWidget(grid_radio)
        mode_layout.addWidget(size_radio)

        # グリッド分割の設定
        grid_page = QWidget()
        rows = QSpinBox()
        rows.setRange(1,100)
        rows.setValue(3)
        colums = QSpinBox()
        colums.setRange(1,100)
        colums.setValue(3)
        
        rows_layout = QHBoxLayout()
        rows_layout.addWidget(QLabel("行数："))
        rows_layout.addWidget(rows)
        
        colums_layout= QHBoxLayout()
        colums_layout.addWidget(QLabel("列数："))
        colums_layout.addWidget(colums)
        
        grid_layout = QVBoxLayout(grid_page)
        grid_layout.addLayout(rows_layout)
        grid_layout.addLayout(colums_layout)
        
        # サイズ分割の設定
        size_page = QWidget()
        width = QSpinBox()
        width.setRange(1,100)
        width.setValue(3)
        height = QSpinBox()
        height.setRange(1,100)
        height.setValue(3)
        
        width_layout = QHBoxLayout()
        width_layout.addWidget(QLabel("幅(px)："))
        width_layout.addWidget(width)
        
        height_layout = QHBoxLayout()
        height_layout.addWidget(QLabel("高さ(px)："))
        height_layout.addWidget(height)
        
        size_layout = QVBoxLayout(size_page)
        size_layout.addLayout(width_layout)
        size_layout.addLayout(height_layout)
        
        
        stack = QStackedWidget()
        stack.addWidget(grid_page)
        stack.addWidget(size_page)
        
        split_layout = QVBoxLayout()
        split_layout.addLayout(mode_layout)
        split_layout.addWidget(stack)
        
        grid_radio.toggled.connect(lambda checked: stack.setCurrentIndex(0 if checked else 1))
        one_right_group.setLayout(split_layout)
        return one_right_group

    # 右側2つ目のグループボックス
    def Two_Right_groupbox(self):
        two_right_group = QGroupBox("ファイル選択")
        
        file_radio = QRadioButton("ファイルを分割")
        file_radio.setChecked(True)
        folder_radio = QRadioButton("フォルダごと分割")
        
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(file_radio)
        mode_layout.addWidget(folder_radio)
        
        two_right_group.setLayout(mode_layout)
        return two_right_group
    
    def three_right_groupbox(self):
        execution_group = QGroupBox("実行")
        execution_btn = QPushButton("実行!")
        
        execution_layout = QHBoxLayout()
        execution_layout.addWidget(execution_btn)
        
        execution_group.setLayout(execution_layout)
        return execution_group
    
    '''def create_split_mode(self):
        

        # --- 切り替え処理 ---'''
        

        
    def Radiobutton_connect(self):
        if self.file_btn.isCheckable():
            self.combo.setVisible(True)    
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.split_image(file_path)
                
                
