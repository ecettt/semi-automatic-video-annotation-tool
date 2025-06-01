from PyQt6.QtWidgets import (
    QToolButton, QSlider, QLabel,
    QHBoxLayout, QPushButton, QLineEdit, QComboBox
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIntValidator

class VideoControls:
    def __init__(self):
        self.play_btn = QToolButton()
        self.prev_frame_btn = QToolButton()
        self.next_frame_btn = QToolButton()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.time_label = QLabel("00:00 / 00:00")


        # Annotation controls
        self.load_btn = QPushButton("Load Video")
        self.add_keyframe_btn = QPushButton("Annotate Frame")
        self.init_tracker_btn = QPushButton("Start Tracking")
        self.edit_bbox_btn = QPushButton("Edit Bounding Box")
        self.interpolate_btn = QPushButton("Interpolate")


        self.export_coco_btn = QPushButton("Export Annotations")
        self.use_pretrained_model_btn = QPushButton("Pre-trained Model")
        self.train_model_btn = QPushButton("Train Model")



        # frame number input
        self.frame_input = QLineEdit()
        self.frame_input.setFixedWidth(80)
        self.frame_input.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.frame_input.setPlaceholderText("Frame #")
        self.frame_input.setValidator(QIntValidator(0, 99999))  # Adjust max value as needed


        # Status label
        self.popup_label = QLabel("")
        self.popup_label.setVisible(False)

        self.setup_ui()

    def setup_ui(self):
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.play_btn)
        layout.addWidget(self.prev_frame_btn)
        layout.addWidget(self.next_frame_btn)
        layout.addWidget(self.slider)
        layout.addWidget(QLabel("Frame:"))
        layout.addWidget(self.frame_input)
        layout.addWidget(self.time_label)
        layout.addWidget(self.interpolate_btn)

        self.slider.setRange(0, 100)
        self.set_styles()

    def set_styles(self):
        # Slider style
        self.slider.setStyleSheet("""
            QSlider {
                min-height: 20px;
            }
            QSlider::groove:horizontal {
                height: 3px;
                background: #555555;
                border-radius: 1px;
            }
            QSlider::sub-page:horizontal {
                background: #1E90FF;
                height: 3px;
                border-radius: 1px;
            }
            QSlider::handle:horizontal {
                background: white;
                width: 12px;
                height: 12px;
                margin: -5px 0;
                border-radius: 6px;
            }
            QSlider::handle:horizontal:hover {
                background: #CCCCCC;
                width: 14px;
                height: 14px;
                margin: -6px 0;
            }
        """)

        # Time label style
        self.time_label.setStyleSheet("""
            QLabel {
                color: white;
                font-size: 12px;
                min-width: 100px;
                padding-left: 5px;
            }
        """)

        # Frame input style
        self.frame_input.setStyleSheet("""
            QLineEdit {
                background-color: #333333;
                color: white;
                border: 1px solid #555555;
                border-radius: 4px;
                padding: 2px 5px;
            }
            QLineEdit:focus {
                border: 1px solid #777777;
            }
        """)

        # Interpolate button style
        self.interpolate_btn.setStyleSheet("""
            QPushButton {
                background-color: #9b59b6;
                color: white;
                font-weight: bold;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #8e44ad;
            }
        """)



        self.export_coco_btn.setStyleSheet("""
            QPushButton {
                background-color: #e67e22;
                color: white;
                font-weight: bold;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #d35400;
            }
        """)

        self.use_pretrained_model_btn.setStyleSheet("""
                            QPushButton {
                                background-color: #e67e22;
                                color: white;
                                font-weight: bold;
                                border-radius: 4px;
                                padding: 6px 12px;
                            }
                            QPushButton:hover {
                                background-color: #d35400;
                            }
                        """)

        self.train_model_btn.setStyleSheet("""
                            QPushButton {
                                background-color: #e67e22;
                                color: white;
                                font-weight: bold;
                                border-radius: 4px;
                                padding: 6px 12px;
                            }
                            QPushButton:hover {
                                background-color: #d35400;
                            }
                        """)

    def create_playback_layout(self):
        layout = QHBoxLayout()
        layout.addWidget(self.play_btn)
        layout.addWidget(self.prev_frame_btn)
        layout.addWidget(self.slider)
        layout.addWidget(self.next_frame_btn)
        layout.addWidget(self.time_label)
        return layout

    def create_button_layout(self):
        layout = QHBoxLayout()
        layout.addWidget(self.load_btn)
        layout.addWidget(self.add_keyframe_btn)
        layout.addWidget(self.init_tracker_btn)
        layout.addWidget(self.edit_bbox_btn)
        layout.addWidget(self.interpolate_btn)
        layout.addWidget(self.export_coco_btn)
        layout.addWidget(self.use_pretrained_model_btn)
        layout.addWidget(self.train_model_btn)
        return layout

    def show_popup(self, message, duration=2000):
        self.popup_label.setText(message)
        self.popup_label.adjustSize()
        self.popup_label.setVisible(True)
        return duration
