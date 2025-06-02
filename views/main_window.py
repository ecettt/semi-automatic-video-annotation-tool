from models.annotation import BoundingBox
import sys
import segmentation_models_pytorch as smp
from ultralytics import YOLO
import numpy as np
from collections import deque
import os

BLUR_WINDOW_SIZE = 20

import torch
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QStyle, QFileDialog, QLabel, QSplitter, QListWidget, \
    QListWidgetItem, QMenu, QDialog, QLineEdit, QPushButton, QInputDialog, QMessageBox, QComboBox, QSlider
from PyQt6.QtGui import QImage, QPixmap, QPalette, QPainter, QIcon, QColor, QFont
from views.video_view import VideoGraphicsView
from views.controls import VideoControls
from models.annotation import VideoAnnotations
from models.tracker import VideoTracker
from models.annotation import BoundingBox
from models.annotation import SegmentationMask
import cv2
from PyQt6.QtCore import QTimer, QRectF, Qt, QSize, QThread, pyqtSignal
from utils.file_utils import export_to_coco, export_to_yolo, export_to_pascal_voc


class FilteredClassDialog(QDialog):
    def __init__(self, class_names):
        super().__init__()
        self.setWindowTitle("Select Object Class")
        self.selected_class = None
        self.class_names = class_names

        layout = QVBoxLayout()
        layout.addWidget(QLabel("Enter object class name:"))
        self.input_field = QLineEdit()
        layout.addWidget(self.input_field)
        self.input_field.textChanged.connect(self.update_list)

        self.list_widget = QListWidget()
        self.list_widget.itemClicked.connect(self.select_item)
        layout.addWidget(self.list_widget)

        self.setLayout(layout)
        self.update_list("")

    def update_list(self, text):
        self.list_widget.clear()
        filtered = [name for name in self.class_names if name.lower().startswith(text.lower())]
        self.list_widget.addItems(filtered)

    def select_item(self, item):
        self.selected_class = item.text()
        self.accept()

def is_blurry(image, global_variances=None, factor=1.0):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    window = list(global_variances)[-BLUR_WINDOW_SIZE:]
    mean = np.mean(window)
    std = np.std(window)
    threshold = mean - factor * std

    return variance < threshold, variance

class VideoAnnotatorWindow(QWidget):
    def __init__(self):
        super().__init__()

        # Initialize components

        self.model_class_id = None
        self.selected_class_name = None
        self.video_path = None
        self.annotations = VideoAnnotations()
        self.tracker = VideoTracker()
        # self.video_view = VideoGraphicsView(self)
        self.video_view = VideoGraphicsView(video_annotator_window=self)
        self.controls = VideoControls()
        self.video_view.set_new_annotation_mode(True)
        self.initial_tracker_bbox = None  # (x, y, w, h) in image coordinates
        self.first_label = None
        self.awaiting_label = False #prevent re-annotation when cancel is pressed
        self.model = None
        self.interpolation_active = False

        self.icon_dir = Path(__file__).parent / "icons"


        self.setup_ui()
        self.setup_connections()

        # Video properties
        self.cap = None
        self.frame_count = 0
        self.skip_blurskip_blurry_frames = False
        self.current_frame = 0
        self.fps = 30
        self.paused = True
        self.video_width = 0
        self.video_height = 0


        # Timer for playback
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)

    def setup_ui(self):
        self.setWindowTitle("Video Annotation Tool")
        self.setGeometry(100, 100, 1200, 700)
        self.resize(1600, 900)

        # Main window styling
        self.setStyleSheet("""
            QWidget {
                background-color: #000000;
            }
            QGraphicsView {
                background-color: #111111;
                border: 2px solid #333333;
                border-radius: 4px;
            }
            QLabel {
                color: #ffffff;
                font-size: 12px;
            }
        """)

        # Main layout - using horizontal splitter for side-by-side layout
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        main_splitter.setHandleWidth(8)  # Slightly wider handle
        main_splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #333333;
                width: 8px;
                margin: 0 5px;
            }
            QSplitter::handle:hover {
                background-color: #444444;
            }
        """)

        # Left side container (sidebar + video area)
        left_container = QWidget()
        left_layout = QHBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 10, 0)  # Right margin for spacing
        left_layout.setSpacing(15)

        # Left sidebar - action buttons (keep existing)
        sidebar = QWidget()
        sidebar.setFixedWidth(120)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        sidebar_layout.setContentsMargins(0, 10, 0, 10)
        sidebar_layout.setSpacing(25)

        icon_path = Path(__file__).parent.parent / "icons"
    # Action buttons (Load, Annotate, etc.)
        action_buttons = [
            (self.controls.load_btn, str(icon_path / "loadVideo.png"), "Load Video"),
            (self.controls.add_keyframe_btn, str(icon_path / "annotateFrame.png"), "Annotate Frame"),
            (self.controls.init_tracker_btn, str(icon_path / "startTracking.png"), "Start Tracking"),
            (self.controls.edit_bbox_btn, str(icon_path / "editBBox.png"), "Edit BBox"),
            (self.controls.interpolate_btn, str(icon_path / "interpolate.png"), "Interpolate"),
            (self.controls.export_coco_btn, str(icon_path / "exportCoco.png"), "Export Annotations"),
            (self.controls.use_pretrained_model_btn, str(icon_path / "use_pretrained_model.png"), "Pre-trained Model"),
            (self.controls.train_model_btn, str(icon_path / "trainModel.png"), "Train Yolov8 Model"),
        ]

        for btn, icon_path, text in action_buttons:
            container = QWidget()
            container_layout = QVBoxLayout(container)
            container_layout.setContentsMargins(0, 0, 0, 0)
            container_layout.setSpacing(8)

            # Load icon from image file
            icon = QIcon(icon_path)
            btn.setIcon(icon)
            btn.setIconSize(QSize(32, 32))  # Adjust size as needed
            btn.setFixedSize(60, 60)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #333333;
                    border: 2px solid #ffffff;
                    border-radius: 30px;
                }
                QPushButton:hover {
                    background-color: #444444;
                }
                QPushButton:pressed {
                    background-color: #555555;
                }
            """)
            btn.setText("")  # Ensure no text appears on button

            container_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)

            # Add text label below button
            label = QLabel(text)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet("color: white; font-size: 12px;")
            container_layout.addWidget(label, 0, Qt.AlignmentFlag.AlignHCenter)

            sidebar_layout.addWidget(container)

        # sidebar_layout.addStretch()
        left_layout.addWidget(sidebar)

        # Video area with controls
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        video_layout.setContentsMargins(5, 5, 5, 5)
        video_layout.setSpacing(10)

        self.video_view.setStyleSheet("""
        QGraphicsView {
            background-color: #0a0a0a;
            border: 1px solid #252525;
            border-radius: 4px;
        }
    """)

        # Add Drawing Mode dropdown above the video display
        self.drawing_mode_dropdown = QComboBox()
        self.drawing_mode_dropdown.addItems(["Bounding Box", "Polygon"])
        self.drawing_mode_dropdown.setStyleSheet("color: white; background-color: #2a2a2a;")
        self.drawing_mode_dropdown.currentTextChanged.connect(self.on_drawing_mode_changed)
        video_layout.addWidget(QLabel("Drawing Mode:", parent=self))
        video_layout.addWidget(self.drawing_mode_dropdown)
        video_layout.addWidget(self.video_view, 1)

        # Playback controls
        playback_layout = QHBoxLayout()
        playback_layout.setContentsMargins(2, 2, 2, 2)
        playback_layout.setSpacing(8)

        playback_buttons = [
            (self.controls.play_btn, QStyle.StandardPixmap.SP_MediaPlay),
            (self.controls.prev_frame_btn, QStyle.StandardPixmap.SP_MediaSkipBackward),
            (self.controls.next_frame_btn, QStyle.StandardPixmap.SP_MediaSkipForward)
        ]

        for btn, icon in playback_buttons:
            self.style_black_button(btn, icon, 40)
            btn.setIcon(self.create_white_icon(icon))
            playback_layout.addWidget(btn)

        playback_layout.addWidget(self.controls.slider)
        playback_layout.addWidget(self.controls.time_label)
        playback_layout.addWidget(QLabel("Frame:"))
        playback_layout.addWidget(self.controls.frame_input)

        video_layout.addLayout(playback_layout)

        # Status label
        self.controls.popup_label.setStyleSheet("""
            background-color: #222222;
            color: white;
            padding: 8px;
            border-radius: 4px;
        """)
        video_layout.addWidget(self.controls.popup_label)

        left_layout.addWidget(video_container)
        main_splitter.addWidget(left_container)

        self.frame_rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_rate_slider.setMinimum(1)
        self.frame_rate_slider.setMaximum(30)
        self.frame_rate_slider.setValue(5)  # Default to 5 FPS
        self.frame_rate_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.frame_rate_slider.setTickInterval(5)
        self.frame_rate_slider.setVisible(False)


        self.frame_rate_label = QLabel("Selected: 5 frames/second")
        self.frame_rate_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_rate_label.setStyleSheet("color: white;")
        self.frame_rate_label.setVisible(False)

        self.output_size_label = QLabel("Output Size: calculating...")
        self.output_size_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.output_size_label.setStyleSheet("color: white;")
        self.output_size_label.setVisible(False)

        self.choose_frame_rate_btn = QPushButton("Choose Frame Rate")
        self.choose_frame_rate_btn.setStyleSheet("""
            QPushButton {
                background-color: #6c5ce7;
                color: white;
                padding: 6px 12px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #5a4cb1;
            }
        """)
        self.choose_frame_rate_btn.setVisible(False)

        # Right side - Annotations list
        annotations_panel = QWidget()
        annotations_layout = QVBoxLayout(annotations_panel)
        annotations_layout.setContentsMargins(10, 10, 10, 10)
        annotations_layout.setSpacing(8)  # Space between title and list

        # Add to layout (e.g., to the right-side annotation panel)
        annotations_layout.addWidget(self.frame_rate_slider)
        annotations_layout.addWidget(self.frame_rate_label)
        annotations_layout.addWidget(self.output_size_label)
        annotations_layout.addWidget(self.choose_frame_rate_btn)


        # Title label for annotations list
        annotations_label = QLabel("Annotated Frames")
        annotations_label.setStyleSheet("""
                QLabel {
                color: #bbbbbb;
                font-weight: bold;
                font-size: 13px;
                padding: 8px 5px;
                border-bottom: 1px solid #353535;
                background-color: #1a1a1a;
                border-radius: 3px;
            }
        """)
        annotations_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        annotations_layout.addWidget(annotations_label)

        # Annotations list widget
        self.annotations_list = QListWidget()
        self.annotations_list.setStyleSheet("""
                QListWidget {
                background-color: #1a1a1a;
                color: #eeeeee;
                border: 1px solid #353535;
                border-radius: 4px;
                font-size: 12px;
                padding: 3px;
            }
            QListWidget::item {
                padding: 8px;
                border-bottom: 1px solid #252525;
                background-color: #222222;
            }
            QListWidget::item:hover {
                background-color: #2a2a2a;
            }
            QListWidget::item:selected {
                background-color: #3a3a3a;
                border: 1px solid #444444;
            }
        """)
        self.annotations_list.setMinimumWidth(250)
        self.annotations_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.annotations_list.customContextMenuRequested.connect(self.show_annotations_context_menu)
        annotations_layout.addWidget(self.annotations_list)

        main_splitter.addWidget(annotations_panel)

        # Set stretch factors (video area gets more space)
        main_splitter.setStretchFactor(0, 4)
        main_splitter.setStretchFactor(1, 1)

        # Set main layout
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.addWidget(main_splitter)
        self.setLayout(main_layout)

    def show_annotations_context_menu(self, pos):
        item = self.annotations_list.itemAt(pos)
        if not item:
            return

        menu = QMenu()
        delete_action = menu.addAction("Delete Annotation")
        edit_action = menu.addAction("Edit Annotation")
        action = menu.exec(self.annotations_list.mapToGlobal(pos))

        if action == delete_action:
            frame_num = item.data(Qt.ItemDataRole.UserRole)
            deleted = False
            if frame_num in self.annotations.keyframes:
                del self.annotations.keyframes[frame_num]
                deleted = True
            if frame_num in self.annotations.polygon_keyframes:
                del self.annotations.polygon_keyframes[frame_num]
                deleted = True
            if frame_num in self.annotations.segmentation_keyframes:
                del self.annotations.segmentation_keyframes[frame_num]
                deleted = True
            if deleted:
                self.update_annotations_list()
                if self.current_frame == frame_num:
                    self.video_view.clear_annotations()
        elif action == edit_action:
            if self.model and self.selected_class_name:
                self.show_popup("Cannot edit label of annotations generated by model", 2000)
                return
            frame_num = item.data(Qt.ItemDataRole.UserRole)

            if frame_num in self.annotations.keyframes and self.annotations.keyframes[frame_num]:
                targets = self.annotations.keyframes[frame_num]
            elif frame_num in self.annotations.polygon_keyframes and self.annotations.polygon_keyframes[frame_num]:
                targets = self.annotations.polygon_keyframes[frame_num]
            elif frame_num in self.annotations.segmentation_keyframes and self.annotations.segmentation_keyframes[
                frame_num]:
                targets = self.annotations.segmentation_keyframes[frame_num]
            else:
                return

            old_label = targets[0].label
            label_dialog = self.LabelInputDialog(old_label)
            result = label_dialog.exec()
            if result == QDialog.DialogCode.Accepted:
                new_label = label_dialog.get_label()
                for obj in targets:
                    obj.label = new_label
                self.update_annotations_list()

    def update_annotations_list(self):
        self.annotations_list.clear()

        all_frames = set(self.annotations.keyframes.keys()) | set(self.annotations.segmentation_keyframes.keys() | set(self.annotations.polygon_keyframes.keys()))

        for frame_num in sorted(all_frames):
            labels = set()
            if frame_num in self.annotations.keyframes:
                bboxes = self.annotations.keyframes[frame_num]
                labels.update([bbox.label for bbox in bboxes])
            if frame_num in self.annotations.segmentation_keyframes:
                masks = self.annotations.segmentation_keyframes[frame_num]
                labels.update([mask.label for mask in masks])
            if frame_num in self.annotations.polygon_keyframes:
                polygons = self.annotations.polygon_keyframes[frame_num]
                labels.update([p.label for p in polygons])

            time_str = self.format_time(frame_num)
            item_text = f"Frame {frame_num} ({time_str}) - {len(labels)} annotation(s) [{', '.join(labels)}]"

            item = QListWidgetItem(item_text)
            item.setData(Qt.ItemDataRole.UserRole, frame_num)
            if frame_num == self.current_frame:
                item.setBackground(QColor(70, 70, 70))

            self.annotations_list.addItem(item)

    def handle_annotation_update(self, frame_index, bboxes):
        self.annotations.add_keyframe(frame_index, bboxes)
        self.update_annotations_list()


    def style_black_button(self, button, icon, size):
        button.setFixedSize(size, size)
        button.setIcon(self.create_white_icon(icon))  # Force white icon
        button.setIconSize(QSize(size // 2, size // 2))
        button.setStyleSheet(f"""
            QPushButton, QToolButton {{
                background-color: #333333;  /* Darker gray for better visibility */
                border: 2px solid #ffffff;
                border-radius: {size // 2}px;
            }}
            QPushButton:hover, QToolButton:hover {{
                background-color: #444444;
            }}
            QPushButton:pressed, QToolButton:pressed {{
                background-color: #555555;
            }}
            QPushButton:disabled, QToolButton:disabled {{
                background-color: #222222;
                border-color: #666666;
            }}
        """)
        button.setText("")

        palette = button.palette()
        palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
        button.setPalette(palette)


    def create_white_icon(self, standard_pixmap):
        """Create a white version of a standard icon"""
        icon = self.style().standardIcon(standard_pixmap)
        pixmap = icon.pixmap(32, 32)  # Get a reasonably sized pixmap
        white_pixmap = pixmap.copy()

        # Paint the icon white
        painter = QPainter(white_pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
        painter.fillRect(white_pixmap.rect(), Qt.GlobalColor.white)
        painter.end()

        return QIcon(white_pixmap)


    def get_stylesheet(self):
        return """
            /* Main window styling */
            QWidget {
                background-color: #343434;
                font-family: 'Segoe UI', Arial, sans-serif;
                color: #ffffff;
            }

            /* Video view area */
            QGraphicsView {
                background-color: #3f3f3f;
                border: 2px solid #2a2a2a;
                border-radius: 4px;
            }

            /* Playback buttons */
            QToolButton {
                background-color: transparent;
                border: none;
                color: white;
            }
            QToolButton:hover {
                background-color: rgba(255, 255, 255, 0.1);
            }
            QToolButton:pressed {
                background-color: rgba(255, 255, 255, 0.2);
            }

            /* Combo box */
            QComboBox {
                background-color: #4a4a4a;
                color: white;
                border: 1px solid #2a2a2a;
                border-radius: 4px;
                padding: 3px;
                min-width: 100px;
            }

            /* Status popup */
            QLabel#popupLabel {
                background-color: #2a2a2a;
                color: white;
                padding: 5px;
                border-radius: 4px;
                font-size: 14px;
            }

            /* Slider */
            QSlider::groove:horizontal {
                height: 6px;
                background: #4a4a4a;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                width: 14px;
                height: 14px;
                background: #ffffff;
                border-radius: 7px;
                margin: -4px 0;
            }
        """

    def style_round_button(self, button, color, text):
        button.setFixedSize(60, 60)
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: {color};
                color: white;
                border: none;
                border-radius: 30px;
                font-size: 10px;
                padding: 5px;
            }}
            QPushButton:hover {{
                background-color: {self.darken_color(color, 15)};
            }}
            QPushButton:pressed {{
                background-color: {self.darken_color(color, 25)};
            }}
        """)
        button.setText("")  # Text will be shown as tooltip

    def darken_color(self, hex_color, percent):
        color = QColor(hex_color)
        return color.darker(100 + percent).name()

    def setup_icons(self):
        icon_size = QSize(24, 24)

        # Playback buttons
        self.controls.play_btn.setIconSize(icon_size)
        self.controls.prev_frame_btn.setIconSize(icon_size)
        self.controls.next_frame_btn.setIconSize(icon_size)

        # Set white icons
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)

        self.controls.play_btn.setPalette(palette)
        self.controls.prev_frame_btn.setPalette(palette)
        self.controls.next_frame_btn.setPalette(palette)

        self.controls.play_btn.setIcon(self.make_white_icon(QStyle.StandardPixmap.SP_MediaPlay))
        self.controls.prev_frame_btn.setIcon(self.make_white_icon(QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.controls.next_frame_btn.setIcon(self.make_white_icon(QStyle.StandardPixmap.SP_MediaSkipForward))

        action_buttons = [
            (self.controls.load_btn, "icons/loadVideo.png"),
            (self.controls.add_keyframe_btn, "icons/saveFrame.png"),
            (self.controls.init_tracker_btn, "icons/startTrack.png"),
            (self.controls.edit_bbox_btn, "icons/editBox.png"),
            (self.controls.interpolate_btn, "icons/interpolate.png"),
            (self.controls.interpolate_btn, "icons/interpolate.png")  ]


        for btn, icon_path in action_buttons:
            # Create icon (with fallback to standard icons if needed)
            if isinstance(icon_path, str):  # Custom image path
                icon = QIcon(icon_path)
                if icon.isNull():  # Fallback if image not found
                    if "load" in icon_path:
                        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
                    elif "save" in icon_path:
                        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton)
                    # Add other fallbacks as needed
            else:  # Standard icon
                icon = self.style().standardIcon(icon_path)

        btn.setIcon(icon)
        btn.setIconSize(QSize(24, 24))
        btn.setText("")  # Remove any text
        btn.setToolTip("")  # Optional: remove tooltips if present

    def go_to_frame(self):
        if not self.cap:
            return

        try:
            frame_num = int(self.controls.frame_input.text())
            frame_num = max(0, min(frame_num, self.frame_count - 1))  # Clamp to valid range

            self.current_frame = frame_num
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = self.cap.read()

            if ret:
                self.process_frame(frame)
                self.update_controls()
        except ValueError:
            pass

    def update_frame_input_from_slider(self, value):
        if not self.cap:
            return

        # Calculate the frame number based on the slider value
        frame_num = int((value / 100) * self.frame_count)
        self.controls.frame_input.setText(str(frame_num))


    def setup_connections(self):
        # Playback controls
        self.controls.play_btn.clicked.connect(self.toggle_playback)
        self.controls.prev_frame_btn.clicked.connect(self.prev_frame)
        self.controls.next_frame_btn.clicked.connect(self.next_frame)
        self.controls.slider.sliderMoved.connect(self.seek_video)
        self.controls.frame_input.returnPressed.connect(self.go_to_frame)
        self.controls.slider.sliderMoved.connect(self.update_frame_input_from_slider)
        # Annotation controls
        self.controls.load_btn.clicked.connect(self.load_video)
        self.controls.add_keyframe_btn.clicked.connect(self.add_keyframe)
        self.controls.init_tracker_btn.clicked.connect(self.init_tracker)
        self.controls.edit_bbox_btn.clicked.connect(self.edit_bbox)
        self.controls.interpolate_btn.clicked.connect(self.interpolate_annotations)
        self.controls.export_coco_btn.clicked.connect(self.export_annotations_trigger)
        self.controls.use_pretrained_model_btn.clicked.connect(self.use_pretrained_model)
        self.controls.train_model_btn.clicked.connect(self.train_model)
        self.annotations_list.itemClicked.connect(self.on_annotation_item_clicked)



    def on_annotation_item_clicked(self, item):
        frame_num = item.data(Qt.ItemDataRole.UserRole)
        self.current_frame = frame_num
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = self.cap.read()
        if ret:
            self.process_frame(frame)
            self.update_controls()

    def update_frame_rate_label(self, value):
        self.frame_rate_label.setText(f"Selected: {value} frames/second")
        if self.cap:
            duration_sec =  self.frame_count / self.fps if self.fps > 0 else 0
            frame_count = int(duration_sec * value)
            self.output_size_label.setText(f"Output size: {frame_count} frames ")

    def apply_selected_frame_rate(self):
        selected_fps = self.frame_rate_slider.value()
        self.show_popup(f"Frame rate set to {selected_fps} FPS", 2000)
        # Optional: store for use in export or annotation logic
        self.selected_export_fps = selected_fps



    def show_popup(self, message, duration=2000):
        duration = self.controls.show_popup(message, duration)
        QTimer.singleShot(duration, self.controls.popup_label.hide)

    def load_video(self):
                # If a video is already loaded and there are annotations, prompt for export
        if self.cap and self.annotations.keyframes:
            confirm_box = QMessageBox(self)
            confirm_box.setIcon(QMessageBox.Icon.Warning)
            confirm_box.setWindowTitle("Export Annotations?")
            confirm_box.setText("You have unsaved annotations. Do you want to export them before loading a new video?\nIf not, they will be lost.")
            confirm_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel)
            response = confirm_box.exec()

            if response == QMessageBox.StandardButton.Cancel:
                return
            elif response == QMessageBox.StandardButton.Yes:
                self.export_annotations_trigger()

            # Clear model and related state
            self.model = None
            self.model_type = None
            self.model_class_id = None
            self.selected_class_name = None
            if hasattr(self, 'selected_export_fps'):
                del self.selected_export_fps

            # Clear current annotations
            self.annotations = VideoAnnotations()
            self.annotations_list.clear()

        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Video File", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
        self.video_path = file_name

        if file_name:
            skip_blur_msg = QMessageBox.question(
                self,
                "Skip Blurry Frames",
                "Do you want to skip blurry frames during playback?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            self.skip_blurry_frames = skip_blur_msg == QMessageBox.StandardButton.Yes

            # Stop any existing playback
            self.timer.stop()
            self.paused = True
            self.tracker.reset()
            self.update_play_button()
            self.annotations_list.clear()

            # Load new video
            self.cap = cv2.VideoCapture(file_name)
            if not self.cap.isOpened():
                self.show_popup("Error loading video file", 3000)
                return

            # Get video properties
            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.duration = self.frame_count / self.fps if self.fps > 0 else 0

            self.controls.slider.setMaximum(100)

            self.current_frame = 0
            self.video_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Set timer interval
            self.timer.setInterval(int(1000 / self.fps) if self.fps > 0 else 33)

            # Reset view
            self.video_view.set_editing_mode(False)
            self.video_view.clear_annotations()
            self.next_frame()
            self.update_controls()



    def toggle_playback(self):
        if not self.cap:
            self.show_popup("No video loaded", 2000)
            return

        # Prevent playback if label confirmation was cancelled
        if hasattr(self, 'awaiting_label_confirmation') and self.awaiting_label_confirmation:
            self.show_popup("Please confirm the object label before playing the video", 2000)
            return

        if not self.annotations.current_label and self.annotations.current_label.strip() == "" and not hasattr(self, 'selected_class_name'):
            self.show_popup("Please enter an object label before playing the video", 2000)
            return


        # If at end of video and paused, rewind when play is pressed
        if self.current_frame >= self.frame_count - 1 and self.paused:
            self.current_frame = 0
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            # Reinitialize the tracker if it was previously active
            if self.tracker and self.initial_tracker_bbox:
                ret, frame = self.cap.read()
                if ret:
                    x, y, w, h = self.initial_tracker_bbox
                    tracker_type ="CSRT"
                    success = self.tracker.initialize(frame, (x, y, w, h), tracker_type)
                    if success:
                        video_item_rect = self.video_view.video_pixmap_item.sceneBoundingRect()
                        scale_x = video_item_rect.width() / frame.shape[1]
                        scale_y = video_item_rect.height() / frame.shape[0]
                        scene_x = video_item_rect.x() + x * scale_x
                        scene_y = video_item_rect.y() + y * scale_y
                        scene_w = w * scale_x
                        scene_h = h * scale_y
                        self.video_view.set_current_bbox(
                            QRectF(scene_x, scene_y, scene_w, scene_h),
                            Qt.GlobalColor.blue,
                            show_handles=False
                        )

            self.paused = False
            self.timer.start()
            self.update_play_button()
            return

        self.paused = not self.paused
        if not self.paused:
            self.timer.start()
        else:
            self.timer.stop()

        self.update_play_button()


    def update_play_button(self):
        # Create white icons for both states
        play_icon = self.create_white_icon(QStyle.StandardPixmap.SP_MediaPlay)
        pause_icon = self.create_white_icon(QStyle.StandardPixmap.SP_MediaPause)

        # Set the appropriate icon
        self.controls.play_btn.setIcon(pause_icon if not self.paused else play_icon)

        # Ensure the icon stays white
        palette = self.controls.play_btn.palette()
        palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
        self.controls.play_btn.setPalette(palette)


    def update_controls(self):
        if self.cap and self.frame_count > 0:
            slider_value = int((self.current_frame / self.frame_count) * 100)
            self.controls.slider.setValue(slider_value)

        # """Update all playback controls (slider, time label, and frame input)"""
        # if self.cap:
        #     # Update slider position
        #     slider_value = int((self.current_frame / self.frame_count) * 100)
        #     self.controls.slider.setValue(slider_value)

            # Update time display
            self.controls.time_label.setText(
                f"{self.format_time(self.current_frame)} / {self.format_time(self.frame_count)}"
            )

            # Update frame number input (only if it's not focused to avoid typing conflicts)
            if not self.controls.frame_input.hasFocus():
                self.controls.frame_input.setText(str(self.current_frame))

    def format_time(self, frame):
        seconds = int(frame / self.fps) if self.fps > 0 else 0
        minutes = seconds // 60
        seconds = seconds % 60
        return f"{minutes:02}:{seconds:02}"

    def next_frame(self):
        if not self.cap or not self.cap.isOpened():
            return

        if self.current_frame >= self.frame_count - 1:
            # Video reached the end - stop playback but don't rewind
            self.timer.stop()
            self.paused = True
            self.update_play_button()
            return

        # Read frame
        ret, frame = self.cap.read()
        if not ret:
            return

        # Maintain rolling list of frame variances for dynamic blur detection
        if not hasattr(self, 'frame_variances'):
            self.frame_variances = deque(maxlen=BLUR_WINDOW_SIZE)
        blurry, variance = is_blurry(frame, self.frame_variances, factor=1.0)
        self.frame_variances.append(variance)

        # Update frame counter
        # self.current_frame += 1

        if self.skip_blurry_frames and len(self.frame_variances) >= BLUR_WINDOW_SIZE:
            if blurry:
                mean = np.mean(self.frame_variances)
                std = np.std(self.frame_variances)
                threshold = mean - 1.0 * std
                print(f"Skipped blurry frame {self.current_frame} (Variance: {variance:.2f}, Threshold: {threshold:.2f})")
                self.current_frame += 1
                return

        if self.model and self.model_class_id is not None and hasattr(self, 'selected_export_fps'):
            frame_interval = int(self.fps / self.selected_export_fps)
            if self.current_frame % frame_interval == 0:
                if getattr(self, 'model_type', None) == "YOLO":
                    results = self.model.predict(frame, imgsz=640, conf=0.25, verbose=False)
                    for r in results:
                        for box in r.boxes:
                            if int(box.cls) == self.model_class_id:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                bbox_width = x2 - x1
                                bbox_height = y2 - y1
                                bbox = BoundingBox(x1, y1, bbox_width, bbox_height, label=self.selected_class_name)
                                self.annotations.add_keyframe(self.current_frame, [bbox])
                                self.update_annotations_list()
                elif getattr(self, 'model_type', None) == "YOLO-Seg":
                    results = self.model.predict(frame, imgsz=640, conf=0.25, verbose=False)
                    for r in results:
                        if r.masks is not None:
                            for mask, cls_id in zip(r.masks.data, r.boxes.cls):
                                if int(cls_id) == self.model_class_id:
                                    binary_mask = mask.cpu().numpy().astype(np.uint8)
                                    resized_mask = cv2.resize(binary_mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                                    segmentation = SegmentationMask(mask=resized_mask, label=self.selected_class_name)
                                    self.annotations.add_segmentation_frame(self.current_frame, [segmentation])
                                    self.update_annotations_list()
                elif getattr(self, 'model_type', None) == "EfficientNet":
                    try:
                        input_tensor = self.preprocess_for_segmentation(frame)
                        with torch.no_grad():
                            output = self.model(input_tensor.to(self.device))
                            probs = torch.sigmoid(output).squeeze().cpu().numpy()

                            if self.model_class_id < probs.shape[0]:
                                h, w = frame.shape[:2]
                                class_prob = probs[self.model_class_id]
                                class_prob_resized = cv2.resize(class_prob, (w, h), interpolation=cv2.INTER_LINEAR)
                                class_mask = (class_prob_resized > 0.5).astype(np.uint8)

                                # selected_frame = int(self.controls.frame_input.text()) if self.controls.frame_input.text() else -1
                                mask_area = np.sum(class_mask)
                                if mask_area < 50:
                                    print(f"Skipping frame {self.current_frame} — insignificant mask area ({mask_area} pixels).")
                                else:
                                    mask = SegmentationMask(mask=class_mask, label=self.selected_class_name)
                                    self.annotations.add_segmentation_frame(self.current_frame, [mask])
                                    self.update_annotations_list()
                    except Exception as e:
                        print(f"Segmentation prediction error: {str(e)}")

        if self.tracker and self.tracker.is_tracking and hasattr(self, 'selected_export_fps'):
            frame_interval = int(self.fps / self.selected_export_fps)
            if self.current_frame % frame_interval == 0:
                last_bbox = self.tracker.get_last_bbox() if hasattr(self.tracker, "get_last_bbox") else None
                if last_bbox:
                    x, y, w, h = map(int, last_bbox)
                    bbox = BoundingBox(x, y, w, h, label=self.first_label)
                    self.annotations.add_keyframe(self.current_frame, [bbox])
                    self.update_annotations_list()
        # Handle interpolation-based annotation
        if self.interpolation_active and hasattr(self, 'selected_export_fps'):
            frame_interval = max(1, int(self.fps / self.selected_export_fps))
            if self.current_frame % frame_interval == 0:
                interpolated_boxes = self.annotations.interpolated_frames.get(self.current_frame, [])
                if interpolated_boxes:
                    if self.current_frame not in self.annotations.keyframes:
                        self.annotations.keyframes[self.current_frame] = interpolated_boxes
                    else:
                        self.annotations.keyframes[self.current_frame].extend(interpolated_boxes)
                    self.update_annotations_list()

        self.process_frame(frame)
        self.update_controls()

        self.current_frame += 1


    def prev_frame(self):
        if not self.cap or self.current_frame <= 0:
            return

        self.paused = True
        self.update_play_button()
        self.timer.stop()

        self.current_frame = max(0, self.current_frame - 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()

        if ret:
            self.process_frame(frame)
            self.update_controls()


    def seek_video(self, value):
        if not self.cap:
            return

        # value artık slider'ın gerçek maksimumuna göre işleniyor
        self.current_frame = int((value / self.controls.slider.maximum()) * self.frame_count)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
        ret, frame = self.cap.read()
        if ret:
            self.process_frame(frame)
            self.update_controls()

    def interpolate_annotations(self):
        """Interpolate between keyframes"""
        if len(self.annotations.keyframes) < 2:
            self.show_popup("Need at least 2 keyframes to interpolate", 2000)
            return

        # Store current frame position
        current_pos = self.current_frame

        try:
            self.annotations._update_interpolations()
            self.show_popup(f"Interpolated between {len(self.annotations.keyframes)} keyframes", 2000)

            if not self.prompt_user_for_fps_and_confirmation():
                return


            self.current_frame = 0
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.controls.slider.setValue(0)
            self.paused = False
            self.timer.start()
            self.update_play_button()

            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)
            ret, frame = self.cap.read()
            if ret:
                self.process_frame(frame)
                self.interpolation_active = True

        except Exception as e:
            self.show_popup(f"Interpolation error: {str(e)}", 3000)
            print(f"Interpolation error: {str(e)}")


    def process_frame(self, frame):
        # Convert frame to proper format if needed
        if frame.dtype != 'uint8':
            frame = frame.astype('uint8')

        # Convert to RGB format
        if len(frame.shape) == 2:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_RGBA2RGB)
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Update video display
        h, w, ch = frame_rgb.shape
        q_img = QImage(frame_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.video_view.set_video_frame(QPixmap.fromImage(q_img))

        # Get scaling factors for coordinate conversion
        video_rect = self.video_view.video_pixmap_item.sceneBoundingRect()
        scale_x = video_rect.width() / frame.shape[1]
        scale_y = video_rect.height() / frame.shape[0]


        # Handle tracker updates
        tracked_bbox = None
        if self.tracker and self.tracker.is_tracking:
            if self.current_frame > 0:
                success, bbox = self.tracker.update(frame)
                if success:
                    x, y, w, h = bbox
                    tracked_bbox = QRectF(x, y, w, h)
                else:
                    self.tracker.reset()
                    self.video_view.clear_current_bbox()

        # Show tracked bbox if available
        if tracked_bbox:
            scene_x = video_rect.x() + tracked_bbox.x() * scale_x
            scene_y = video_rect.y() + tracked_bbox.y() * scale_y
            scene_w = tracked_bbox.width() * scale_x
            scene_h = tracked_bbox.height() * scale_y

            self.video_view.set_current_bbox(
                QRectF(scene_x, scene_y, scene_w, scene_h),
                Qt.GlobalColor.blue,
                show_handles=False,
            )

        # Model processing
        if self.model and self.model_class_id is not None:
            if self.model_type == "YOLO":
                # YOLO processing (object detection)
                results = self.model.predict(frame, imgsz=640, conf=0.25, verbose=False)
                for r in results:
                    for box in r.boxes:
                        if int(box.cls) == self.model_class_id:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            bbox_width = x2 - x1
                            bbox_height = y2 - y1
                            scene_x = video_rect.x() + x1 * scale_x
                            scene_y = video_rect.y() + y1 * scale_y
                            scene_w = bbox_width * scale_x
                            scene_h = bbox_height * scale_y
                            self.video_view.set_current_bbox(
                                QRectF(scene_x, scene_y, scene_w, scene_h),
                                Qt.GlobalColor.green,
                                show_handles=False,
                            )

                            score = float(box.conf[0]) * 100
                            label_text = f"{self.selected_class_name}: {score:.1f}%"
                            pixmap = self.video_view.video_pixmap_item.pixmap().copy()
                            painter = QPainter(pixmap)
                            painter.setPen(Qt.GlobalColor.white)
                            painter.setFont(QFont("Arial", 10))
                            painter.drawText(int(scene_x), int(scene_y - 5), label_text)
                            painter.end()

                            self.video_view.video_pixmap_item.setPixmap(pixmap)

            elif self.model_type == "YOLO-Seg":
                results = self.model.predict(frame, imgsz=640, conf=0.25, verbose=False)
                overlay = frame.copy()
                colored_mask = np.zeros_like(frame)

                for r in results:
                    if r.masks is not None:
                        for mask, cls_id in zip(r.masks.data, r.boxes.cls):
                            if int(cls_id) == self.model_class_id:
                                binary_mask = mask.cpu().numpy().astype(np.uint8)
                                color = (0, 255, 0)  # Green
                                resized_mask = cv2.resize(binary_mask, (frame.shape[1], frame.shape[0]),interpolation=cv2.INTER_NEAREST)
                                colored_mask[resized_mask > 0] = color

                alpha = 0.6
                blended = cv2.addWeighted(overlay, 1.0, colored_mask, alpha, 0)
                frame_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
                q_img = QImage(frame_rgb.data, frame_rgb.shape[1], frame_rgb.shape[0],
                               frame_rgb.shape[1] * 3, QImage.Format.Format_RGB888)
                self.video_view.set_video_frame(QPixmap.fromImage(q_img))
                return
            else:
                try:
                    input_tensor = self.preprocess_for_segmentation(frame)

                    with torch.no_grad():
                        output = self.model(input_tensor.to(self.device))
                        probs = torch.sigmoid(output).squeeze().cpu().numpy()
                        class_names = ["background", "cancer", "myoma", "polyp"]

                        # Print detailed segmentation information
                        # print("\nSegmentation Results:")
                        for i, class_name in enumerate(class_names):
                            prob = float(np.mean(probs[i]))
                            class_prob_resized = cv2.resize(probs[i], (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
                            class_mask = (class_prob_resized > 0.5).astype(np.uint8)
                            mask_area = np.sum(class_mask)
                            total_pixels = class_mask.size
                            mask_percentage = (mask_area / total_pixels) * 100

                            # print(f"\nClass: {class_name}")
                            # print(f"  Probability: {prob * 100:.2f}%")
                            # print(f"  Mask Area: {mask_area} pixels")
                            # print(f"  Mask Coverage: {mask_percentage:.2f}%")
                            # print(f"  Mask Shape: {class_mask.shape}")

                            # Find connected components to detect number of instances
                            num_labels, labels = cv2.connectedComponents(class_mask)
                            # print(f"  Number of instances: {num_labels - 1}")

                            # Calculate bounding box for the mask
                            if mask_area > 0:
                                y, x = np.where(class_mask)
                                x_min, x_max = np.min(x), np.max(x)
                                y_min, y_max = np.min(y), np.max(y)
                                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                                # print(f"  Bounding Box: {bbox}")

                        if self.model_class_id is not None and self.model_class_id < probs.shape[0]:
                            h, w = frame.shape[:2]
                            class_prob = probs[self.model_class_id]
                            class_prob_resized = cv2.resize(class_prob, (w, h), interpolation=cv2.INTER_LINEAR)
                            class_mask = (class_prob_resized > 0.5).astype(np.uint8)

                            class_colors = [
                                [0, 0, 0],     # Background
                                [0, 255, 0],   # Cancer, green
                                [255, 0, 0],   # Myoma, blue
                                [0, 0, 255]    # Polyp, red

                            ]

                            overlay = frame.copy()
                            colored_mask = np.zeros_like(frame)
                            if self.model_class_id < len(class_colors):
                                colored_mask[class_mask > 0] = class_colors[self.model_class_id]

                            alpha = 0.7
                            overlay = cv2.addWeighted(overlay, 1.0, colored_mask, alpha, 0)

                            frame_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
                            q_img = QImage(frame_rgb.data, frame_rgb.shape[1], frame_rgb.shape[0],
                                           frame_rgb.shape[1] * 3, QImage.Format.Format_RGB888)
                            self.video_view.set_video_frame(QPixmap.fromImage(q_img))
                        else:
                            self.video_view.set_video_frame(QPixmap.fromImage(QImage()))
                except Exception as e:
                    print(f"Error processing segmentation: {str(e)}")
        else:
            # Handle annotations if no model is selected
            bboxes = self.annotations.get_annotations_for_frame(self.current_frame)
            if bboxes:
                self.video_view.clear_current_bbox()
                show_handles = False if self.interpolation_active else (
                            self.current_frame in self.annotations.keyframes)

                for bbox in bboxes:
                    scene_x = video_rect.x() + bbox.x * scale_x
                    scene_y = video_rect.y() + bbox.y * scale_y
                    scene_w = bbox.width * scale_x
                    scene_h = bbox.height * scale_y

                    self.video_view.set_current_bbox(
                        QRectF(scene_x, scene_y, scene_w, scene_h),
                        Qt.GlobalColor.green,
                        show_handles=show_handles
                    )

    def preprocess_for_segmentation(self, frame):
        # Convert to RGB and resize
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (640, 640))

        # Normalize using ImageNet mean and std
        frame = frame.astype('float32') / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        frame = (frame - mean) / std

        # Convert to tensor
        frame = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()

        return frame

    def reset_tracker(self):
        if self.tracker:
            self.tracker.reset()
        if self.video_view.rect_item:
            current_rect = self.video_view.get_current_bbox()
            self.video_view.set_current_bbox(current_rect, Qt.GlobalColor.red)

    def resize_frame(self, frame):
        if self.video_width == 0 or self.video_height == 0:
            return frame

        view_width = self.video_view.width()
        view_height = self.video_view.height()
        video_aspect = self.video_width / self.video_height
        view_aspect = view_width / view_height

        if video_aspect > view_aspect:
            new_width = view_width
            new_height = int(view_width / video_aspect)
        else:
            new_height = view_height
            new_width = int(view_height * video_aspect)

        return cv2.resize(frame, (new_width, new_height))

    def process_annotations(self, frame):
        # Get annotations for current frame
        bboxes = self.annotations.get_annotations_for_frame(self.current_frame)

        if not bboxes:
            return

        # Convert video coordinates to scene coordinates
        video_item_rect = self.video_view.video_pixmap_item.sceneBoundingRect()
        scale_x = video_item_rect.width() / frame.shape[1]
        scale_y = video_item_rect.height() / frame.shape[0]

        for bbox in bboxes:
            scene_x = video_item_rect.x() + bbox.x * scale_x
            scene_y = video_item_rect.y() + bbox.y * scale_y
            scene_w = bbox.width * scale_x
            scene_h = bbox.height * scale_y

            self.video_view.set_current_bbox(
                QRectF(scene_x, scene_y, scene_w, scene_h),
                Qt.GlobalColor.green
            )

    def process_tracking(self, frame):
        if not self.tracker.tracker:
            return

        success, bbox = self.tracker.update(frame)
        if not success:
            return

        # Convert tracker coordinates to scene coordinates
        video_item_rect = self.video_view.video_pixmap_item.sceneBoundingRect()
        scale_x = video_item_rect.width() / frame.shape[1]
        scale_y = video_item_rect.height() / frame.shape[0]

        x, y, w, h = map(int, bbox)
        scene_x = video_item_rect.x() + x * scale_x
        scene_y = video_item_rect.y() + y * scale_y
        scene_w = w * scale_x
        scene_h = h * scale_y

        self.video_view.set_current_bbox(
            QRectF(scene_x, scene_y, scene_w, scene_h),
            Qt.GlobalColor.blue
        )

    def add_keyframe(self):
        if hasattr(self, 'awaiting_label_confirmation'):
            self.awaiting_label_confirmation = False

        polygon_points = self.video_view.get_current_polygon_points()

        if not self.cap:
            self.show_popup("No video loaded", 2000)
            return

        if not self.video_view.rect_item and not polygon_points:
            self.show_popup("No bounding box or polygon drawn", 2000)
            return

        # Store current frame position
        current_pos = self.current_frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        ret, frame = self.cap.read()
        if not ret:
            self.show_popup("Failed to read video frame", 2000)
            return
        # Ask for object label if first time or after first annotation
        if not hasattr(self, 'first_label'):
            self.first_label = None

        label_dialog = self.LabelInputDialog(self.first_label or "")
        result = label_dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            self.first_label = label_dialog.get_label()
            self.annotations.current_label = self.first_label  # Ensure label sync
            self.awaiting_label_confirmation = False
        else:
            self.awaiting_label_confirmation = True
            return

        if polygon_points:
            self.annotations.add_polygon_keyframe(current_pos, polygon_points, self.first_label)
            self.update_annotations_list()
            self.video_view.clear_drawn_polygon()
            return

        scene_rect = self.video_view.get_current_bbox()
        if not scene_rect:
            self.show_popup("No bounding box available", 2000)
            return

        # Convert to video coordinates
        video_item_rect = self.video_view.video_pixmap_item.sceneBoundingRect()
        scale_x = frame.shape[1] / video_item_rect.width()
        scale_y = frame.shape[0] / video_item_rect.height()

        x = int((scene_rect.x() - video_item_rect.x()) * scale_x)
        y = int((scene_rect.y() - video_item_rect.y()) * scale_y)
        w = int(scene_rect.width() * scale_x)
        h = int(scene_rect.height() * scale_y)


        # Create and add bounding box
        bbox = BoundingBox(x, y, w, h, label=self.first_label)
        self.annotations.add_keyframe(current_pos, [bbox])
        self.update_annotations_list()

        # If in tracking mode, reinitialize tracker with new box
        # if hasattr(self, 'tracker') and self.tracker.is_tracking:
        #     success = self.tracker.initialize(
        #         frame, (x, y, w, h), self.controls.tracker_selector.currentText()
        #     )
        #     if success:
        #         self.show_popup("Tracker reinitialized with new bounding box", 1500)


    def init_tracker(self):
        if not self.cap or not self.video_view.rect_item:
            self.show_popup("Please draw a bounding box first", 2000)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.show_popup("Failed to read video frame", 2000)
            return

        scene_rect = self.video_view.get_current_bbox()
        video_item_rect = self.video_view.video_pixmap_item.sceneBoundingRect()

        # Convert from scene to video coordinates
        scale_x = frame.shape[1] / video_item_rect.width()
        scale_y = frame.shape[0] / video_item_rect.height()

        x = int((scene_rect.x() - video_item_rect.x()) * scale_x)
        y = int((scene_rect.y() - video_item_rect.y()) * scale_y)
        w = int(scene_rect.width() * scale_x)
        h = int(scene_rect.height() * scale_y)

        # Store the initial tracker bbox
        self.initial_tracker_bbox = (x, y, w, h)

        print(f"Initializing tracker at: x={x}, y={y}, w={w}, h={h}")

        # Ask for object label if first time or after first annotation
        if not hasattr(self, 'first_label'):
            self.first_label = None

        label_dialog = self.LabelInputDialog(self.first_label or "")
        result = label_dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            self.first_label = label_dialog.get_label()
            self.annotations.current_label = self.first_label  # Ensure label sync
            self.awaiting_label_confirmation = False
        else:
            self.awaiting_label_confirmation = True
            return

        if not self.prompt_user_for_fps_and_confirmation():
            return

        try:
            success = self.tracker.initialize(frame, (x, y, w, h))
            if success:
                self.video_view.set_current_bbox(scene_rect, Qt.GlobalColor.blue, show_handles=False)
                self.show_popup(f"Tracking started", 2000)
                if self.paused:
                    self.paused = False
                    self.timer.start()
                    self.update_play_button()
            else:
                self.show_popup("Tracker initialization failed", 2000)
        except Exception as e:
            self.show_popup(f"Error: {str(e)}", 3000)

    class LabelInputDialog(QDialog):
        def __init__(self, current_label):
            super().__init__()
            self.setWindowTitle("Confirm Object Label")
            self.label_input = QLineEdit(current_label)
            enter_button = QPushButton("Enter")
            cancel_button = QPushButton("Cancel")
            layout = QVBoxLayout()
            layout.addWidget(QLabel("Confirm or change the object label:"))
            layout.addWidget(self.label_input)
            layout.addWidget(enter_button)
            layout.addWidget(cancel_button)
            self.setLayout(layout)
            enter_button.clicked.connect(self.accept)
            cancel_button.clicked.connect(self.reject)
        def get_label(self):
            return self.label_input.text()

    def edit_bbox(self):
        if not self.video_view.rect_item:
            self.show_popup("No bounding box to edit", 1500)
            return

        # Toggle edit mode
        new_mode = not self.video_view.editing_mode
        self.video_view.set_editing_mode(new_mode)

        # Manage annotation mode
        self.video_view.set_new_annotation_mode(not new_mode)

        if new_mode:
            self.show_popup("Edit Mode: Drag handles or box", 1500)
            if not self.paused:
                self.toggle_playback()  # Pause for editing
        else:
            self.show_popup("View Mode", 1000)


    def export_annotations_trigger(self):
        export_formats = ["COCO", "YOLO", "Pascal VOC"]
        export_format, ok = QInputDialog.getItem(self, "Select Export Format", "Choose format:", export_formats, 0, False)
        if not ok:
            return

        if self.model and self.selected_class_name:
            if export_format == "COCO":
                directory = QFileDialog.getExistingDirectory(self, "Select Directory for COCO Export")
                if directory:
                    json_path = os.path.join(directory, "annotations.json")
                    for frame_bboxes in self.annotations.keyframes.values():
                        for bbox in frame_bboxes:
                            if bbox.width > self.video_width or bbox.height > self.video_height:
                                self.show_popup("Warning: Some annotations may not be in video resolution.", 3000)
                                break
                    export_to_coco(
                        self.annotations,
                        self.video_path,
                        self.video_width,
                        self.video_height,
                        json_path,
                        show_popup=self.show_popup
                    )
                    return
            elif export_format == "YOLO":
                directory = QFileDialog.getExistingDirectory(self, "Select Directory for YOLO Export")
                if directory:
                    export_to_yolo(self.annotations, self.video_path, directory, show_popup=self.show_popup)
                    return
            elif export_format == "Pascal VOC":
                directory = QFileDialog.getExistingDirectory(self, "Select Directory for Pascal VOC Export")
                if directory:
                    export_to_pascal_voc(self.annotations, self.video_path, directory, show_popup=self.show_popup)
                    return

        # Handle export for manually created annotations
        if export_format == "COCO":
            directory = QFileDialog.getExistingDirectory(self, "Select Directory for COCO Export")
            if directory:
                json_path = os.path.join(directory, "annotations.json")
                # Annotations are already stored in video resolution — no scaling is required.
                # Safety check (optional): warn if any bounding box looks incorrectly scaled
                for frame_bboxes in self.annotations.keyframes.values():
                    for bbox in frame_bboxes:
                        if bbox.width > self.video_width or bbox.height > self.video_height:
                            self.show_popup("Warning: Some annotations may not be in video resolution.", 3000)
                            break
                export_to_coco(
                    self.annotations,
                    self.video_path,
                    self.video_width,
                    self.video_height,
                    json_path,
                    show_popup=self.show_popup
                )
        elif export_format == "YOLO":
            directory = QFileDialog.getExistingDirectory(self, "Select Directory for YOLO Export")
            if directory:
                export_to_yolo(self.annotations, self.video_path, directory, show_popup=self.show_popup)
        elif export_format == "Pascal VOC":
            directory = QFileDialog.getExistingDirectory(self, "Select Directory for Pascal VOC Export")
            if directory:
                export_to_pascal_voc(self.annotations, self.video_path, directory, show_popup=self.show_popup)
        else:
            QMessageBox.warning(self, "Export Error", "Unsupported export format selected.")


    def use_pretrained_model(self):
        model_type, ok = QInputDialog.getItem(
            self,
            "Select Model Type",
            "Choose the model you want to use:",
            ["YOLO", "YOLO-Seg", "EfficientNet"],
            0,
            False
        )

        if not ok:
            return

        if self.cap and self.annotations.keyframes:
            confirm_box = QMessageBox(self)
            confirm_box.setIcon(QMessageBox.Icon.Warning)
            confirm_box.setWindowTitle("Export Annotations?")
            confirm_box.setText("You have unsaved annotations from the previous video. Do you want to export them before proceeding?\nIf not, they will be lost.")
            confirm_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel)
            response = confirm_box.exec()
            if response == QMessageBox.StandardButton.Cancel:
                return
            elif response == QMessageBox.StandardButton.Yes:
                self.export_annotations_trigger()

        # Clear previous annotations and model state
        self.model = None
        self.model_type = None
        self.model_class_id = None
        self.selected_class_name = None
        self.annotations = VideoAnnotations()
        self.annotations_list.clear()
        self.video_view.clear_annotations()
        self.video_view.set_video_frame(QPixmap())
        if hasattr(self, 'selected_export_fps'):
            del self.selected_export_fps

        if model_type == "YOLO":
            model = YOLO('yolo11n.pt')
            class_names = list(model.names.values())
        elif model_type == "YOLO-Seg":
            # model = InstanceSegmentation(model="yolo11n-seg.pt", show=False)
            model = YOLO("yolo11n-seg.pt")
            class_names = list(model.model.names.values())
        else:
            try:
                model = smp.Unet(
                    encoder_name="efficientnet-b4",
                    encoder_weights=None,
                    in_channels=3,
                    classes=4  # cancer, polyp, myoma
                )

                efficientNet_path = Path(__file__).parent.parent / "efficientnet"
                checkpoint_path = str(efficientNet_path / "efficientnet_unet_best_model.pth")

                if not checkpoint_path:
                    return

                # Load checkpoint
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                checkpoint = torch.load(checkpoint_path, map_location=device)

                if 'model_state_dict' in checkpoint:
                    # Load model weights
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)

                model.to(device)
                model.eval()

                self.device = device
                class_names = ["background","cancer", "myoma", "polyp"]

            except Exception as e:
                self.show_popup(f"Failed to load model: {str(e)}", 3000)
                return

        if model_type == "EfficientNet":
            dialog = FilteredClassDialog(class_names[1:])  # sadece ["cancer", "myoma", "polyp"]
        else:
            dialog = FilteredClassDialog(class_names)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.selected_class:
            selected_class = dialog.selected_class
            self.selected_class_name = selected_class
            self.model = model
            self.model_type = model_type

            if model_type == "YOLO":
                self.model_class_id = [k for k, v in model.names.items() if v == selected_class][0]
            elif model_type == "YOLO-Seg":
                self.model_class_id = [k for k, v in model.names.items() if v == selected_class][0]
            else:
                self.model_class_id = class_names.index(selected_class)

            file_name, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
            if not file_name:
                return
            self.video_path = file_name
            self.cap = cv2.VideoCapture(file_name)
            if not self.cap.isOpened():
                self.show_popup("Failed to load video file", 2000)
                return

            skip_blur_msg = QMessageBox.question(
                self,
                "Skip Blurry Frames",
                "Do you want to skip blurry frames during annotation?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            self.skip_blurry_frames = skip_blur_msg == QMessageBox.StandardButton.Yes

            self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))

            if not self.prompt_user_for_fps_and_confirmation():
                return

            self.video_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.current_frame = 0

            self.timer.setInterval(int(1000 / self.fps) if self.fps > 0 else 33)

            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if ret:
                self.process_frame(frame)
                self.update_controls()


    def prompt_user_for_fps_and_confirmation(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Select Frame Rate")
        layout = QVBoxLayout()

        slider_label = QLabel(f"Selected: {self.frame_rate_slider.value()} frames/second")
        duration_sec = self.frame_count / self.fps if self.fps > 0 else 0
        initial_frame_count = int(duration_sec * self.frame_rate_slider.value())
        slider_frame_count = QLabel(f"{initial_frame_count} frames will be exported in total.")
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(1)
        slider.setMaximum(int(self.fps))
        slider.setValue(self.frame_rate_slider.value())
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(1)

        def update_label_and_frame_count(value):
            slider_label.setText(f"Selected: {value} frames/second")
            duration_sec = self.frame_count / self.fps if self.fps > 0 else 0
            frame_count = int(duration_sec * value)
            slider_frame_count.setText(f"{frame_count} frames will be exported in total.")

        slider.valueChanged.connect(update_label_and_frame_count)

        confirm_button = QPushButton("Confirm")
        confirm_button.clicked.connect(dialog.accept)

        layout.addWidget(QLabel("Choose frames per second:"))
        layout.addWidget(slider)
        layout.addWidget(slider_label)
        layout.addWidget(slider_frame_count)
        layout.addWidget(confirm_button)
        dialog.setLayout(layout)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected_fps = slider.value()
            self.selected_export_fps = selected_fps
            self.frame_rate_label.setText(f"Selected: {selected_fps} frames/second")
            duration_sec = self.frame_count / self.fps if self.fps > 0 else 0
            frame_count = int(duration_sec * selected_fps)
            self.output_size_label.setText(f"Output Size: {frame_count} images")
            return True

        return False


    def on_drawing_mode_changed(self, mode):
        if mode == "Polygon":
            self.video_view.enable_polygon_mode(True)
            self.video_view.clear_current_bbox()
            self.video_view.clear_resize_handles()
        else:
            self.video_view.enable_polygon_mode(False)
            self.video_view.clear_drawn_polygon()
            self.video_view.polygon_item = None
            self.video_view.set_new_annotation_mode(True)

    def train_model(self):
        if not self.annotations.keyframes:
            self.show_popup("No annotated frames to train on", 2000)
            return

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        directory = os.path.join(project_root, "yolo_exports")
        os.makedirs(directory, exist_ok=True)

        # Export dataset with splitting and data.yaml
        export_to_yolo(self.annotations, self.video_path, directory, show_popup=self.show_popup)

        yaml_path = os.path.join(directory, "data.yaml")
        total_epochs = 10  # Must match epochs in training command below!
        train_command = f"yolo task=detect mode=train model=yolov8s.pt data=data.yaml epochs={total_epochs} imgsz=640"

        try:
            import subprocess
            from PyQt6.QtWidgets import QProgressDialog, QApplication, QMessageBox
            import re

            # Show modal progress dialog
            progress = QProgressDialog("Training model...", None, 0, total_epochs, self)
            progress.setWindowModality(Qt.WindowModality.ApplicationModal)
            progress.setCancelButton(None)
            progress.setWindowTitle("Training")
            progress.setMinimumDuration(0)
            progress.setValue(0)
            progress.show()
            QApplication.processEvents()

            # Run YOLO training command
            process = subprocess.Popen(
                train_command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=directory
            )

            print("Training started...")
            # Progress bar enhancement: parse epoch numbers and update progress
            for line in process.stdout:
                print(line.strip())
                # Look for lines like "1/10", "2/10", ..., "10/10" at the start of the line
                epoch_match = re.search(r"^(\d+)/(\d+)", line.strip())
                if epoch_match:
                    current_epoch = int(epoch_match.group(1))
                    progress.setValue(current_epoch)
                    print(f"[DEBUG] Epoch progress: {current_epoch}")
                QApplication.processEvents()  # Keep UI responsive

            process.wait()

            progress.setValue(total_epochs)

            if process.returncode == 0:
                progress.close()

                from pathlib import Path

                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
                runs_dir = os.path.join(project_root, "runs", "detect")
                exp_dirs = sorted(Path(runs_dir).glob("train*"), key=os.path.getmtime, reverse=True)

                if not exp_dirs:
                    self.show_popup("Model training complete but no training run directory was found.", 3000)
                    return

                best_model_path = os.path.join(exp_dirs[0], "weights", "best.pt")
                if not os.path.exists(best_model_path):
                    self.show_popup("Model training complete but best.pt not found.", 3000)
                    return

                from PyQt6.QtWidgets import QApplication
                QApplication.processEvents()

                reply = QMessageBox.question(
                    self,
                    "Training Complete",
                    f"Model training completed successfully!\n\nModel saved at:\n{best_model_path}\n\nDo you want to try this model now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                )

                if reply == QMessageBox.StandardButton.Yes:
                    from ultralytics import YOLO
                    self.model = YOLO(best_model_path)
                    self.model_type = "YOLO"
                    self.model_class_id = 0
                    self.selected_class_name = self.model.names[self.model_class_id]

                    if self.annotations.keyframes:
                        confirm = QMessageBox.question(
                            self,
                            "Clear Annotations",
                            "Annotated Frames list is not empty. Do you want to clear existing annotations before using the trained model?",
                            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
                        )
                        if confirm == QMessageBox.StandardButton.Yes:
                            self.annotations = VideoAnnotations()
                            self.annotations_list.clear()
                            self.video_view.clear_annotations()

                    if not self.prompt_user_for_fps_and_confirmation():
                        return

                    if self.cap:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame = 0
                        self.paused = False
                        self.timer.start()
                        self.update_play_button()
            else:
                progress.close()
                self.show_popup("Model training failed. See console for details.", 4000)
        except Exception as e:
            self.show_popup(f"Training error: {str(e)}", 4000)

    def update_current_bbox_from_scene(self, rect):
        if not self.video_view.editing_mode:
            return
        x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
        print(f"Updated bbox: x={x}, y={y}, w={w}, h={h}")

        label = self.selected_class_name or self.first_label
        if self.current_frame is not None and label:
            if self.current_frame not in self.annotations.keyframes:
                return
            self.annotations.keyframes[self.current_frame] = []

            # ➕ Yeni bbox ekle
            bbox = BoundingBox(x, y, w, h, label)
            self.annotations.add_keyframe(self.current_frame, [bbox])
            self.update_annotations_list()