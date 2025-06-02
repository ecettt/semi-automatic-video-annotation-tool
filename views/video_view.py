from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QMenu
from PyQt6.QtWidgets import QGraphicsPolygonItem
from PyQt6.QtGui import QPen, QBrush, QColor, QPainter, QPolygonF
from PyQt6.QtCore import Qt, QRectF

class VideoGraphicsView(QGraphicsView):
    def __init__(self, parent=None, video_annotator_window=None):
        super().__init__(parent)
        self.video_annotator_window = video_annotator_window
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setOptimizationFlag(QGraphicsView.OptimizationFlag.DontAdjustForAntialiasing, True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # Add this line
        self.drawing = False
        self.resizing = False
        self.moving = False
        self.start_pos = None
        self.end_pos = None
        self.rect_item = None
        self.polygon_mode = False
        self.current_polygon_points = []
        self.polygon_item = None
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bbox_selected = False
        self.video_pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.video_pixmap_item)
        self.resize_handle_size = 8
        self.resize_handles = []
        self.active_handle = None
        self.original_rect = None
        self.editing_mode = False
        self.new_annotation_mode = False

    def enable_polygon_mode(self, enabled=True):
        self.polygon_mode = enabled
        self.set_new_annotation_mode(enabled)
        self.current_polygon_points = []
        if self.polygon_item:
            self.scene.removeItem(self.polygon_item)
            self.polygon_item = None

    def clear_drawn_polygon(self):
        if self.polygon_item:
            self.scene.removeItem(self.polygon_item)
            self.polygon_item = None
        self.current_polygon_points = []


    def set_new_annotation_mode(self, enabled):
        self.new_annotation_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setInteractive(True)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def set_editing_mode(self, enabled):
        self.editing_mode = enabled
        if self.rect_item:
            if enabled:
                # Enable editing features
                self.rect_item.setPen(QPen(Qt.GlobalColor.yellow, 2))
                self.draw_resize_handles()
                self.setDragMode(QGraphicsView.DragMode.NoDrag)
                self.setInteractive(True)
                # Keep annotation mode enabled for drawing new boxes
                self.set_new_annotation_mode(True)
            else:
                # Disable editing features
                self.rect_item.setPen(QPen(Qt.GlobalColor.red, 2))
                self.clear_resize_handles()
                self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def set_video_frame(self, pixmap):
        self.video_pixmap_item.setPixmap(pixmap)
        scene_rect = QRectF(0, 0, pixmap.width(), pixmap.height())
        self.scene.setSceneRect(scene_rect)
        self.fitInView(scene_rect, Qt.AspectRatioMode.KeepAspectRatio)
        self.setInteractive(True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setFocus()

    def resizeEvent(self, event):
        if self.scene and self.video_pixmap_item.pixmap():
            self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        super().resizeEvent(event)

    def clear_annotations(self):
        if self.rect_item:
            self.scene.removeItem(self.rect_item)
            self.rect_item = None
        self.clear_resize_handles()

    def clear_resize_handles(self):
        for handle in self.resize_handles:
            if handle in self.scene.items():
                self.scene.removeItem(handle)
        self.resize_handles.clear()

    def keyPressEvent(self, event):
        if self.editing_mode:
            if event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and self.rect_item:
                self.clear_annotations()
                # Enable drawing mode automatically after deletion
                self.set_new_annotation_mode(True)
                self.setFocus()  # Ensure we keep keyboard focus
                return
        super().keyPressEvent(event)


    def create_resize_handles(self, rect):
        handles = []
        # Top-left
        handles.append(QRectF(rect.topLeft().x() - self.resize_handle_size / 2,
                            rect.topLeft().y() - self.resize_handle_size / 2,
                            self.resize_handle_size, self.resize_handle_size))
        # Top-right
        handles.append(QRectF(rect.topRight().x() - self.resize_handle_size / 2,
                            rect.topRight().y() - self.resize_handle_size / 2,
                            self.resize_handle_size, self.resize_handle_size))
        # Bottom-left
        handles.append(QRectF(rect.bottomLeft().x() - self.resize_handle_size / 2,
                            rect.bottomLeft().y() - self.resize_handle_size / 2,
                            self.resize_handle_size, self.resize_handle_size))
        # Bottom-right
        handles.append(QRectF(rect.bottomRight().x() - self.resize_handle_size / 2,
                            rect.bottomRight().y() - self.resize_handle_size / 2,
                            self.resize_handle_size, self.resize_handle_size))
        return handles

    def draw_resize_handles(self):
        if not self.rect_item:
            return

        self.clear_resize_handles()

        rect = self.rect_item.rect()
        handles = self.create_resize_handles(rect)

        for handle_rect in handles:
            handle = self.scene.addRect(handle_rect, QPen(Qt.GlobalColor.white), Qt.GlobalColor.black)
            self.resize_handles.append(handle)

    def get_handle_at(self, pos):
        for i, handle in enumerate(self.resize_handles):
            if handle.sceneBoundingRect().contains(pos):
                return i
        return None

    def is_point_in_video(self, point):
        if not self.video_pixmap_item.pixmap():
            return False
        video_rect = self.video_pixmap_item.sceneBoundingRect()
        return video_rect.contains(point)

    def mousePressEvent(self, event):
        if not self.video_pixmap_item.pixmap():
            return

        scene_pos = self.mapToScene(event.pos())
        if not self.is_point_in_video(scene_pos):
            return
        if not self.editing_mode and not self.new_annotation_mode:
            return

        # Polygon drawing mode
        if event.button() == Qt.MouseButton.LeftButton:
            if self.polygon_mode:
                self.current_polygon_points.append(scene_pos)
                if len(self.current_polygon_points) > 1:
                    if self.polygon_item:
                        self.scene.removeItem(self.polygon_item)
                    polygon = QPolygonF(self.current_polygon_points)
                    self.polygon_item = self.scene.addPolygon(
                        polygon,
                        QPen(Qt.GlobalColor.green, 2),
                        QBrush(QColor(0, 255, 0, 50))
                    )
                return
            # Handle resize/move first if applicable
            if self.rect_item and self.resize_handles:
                self.active_handle = self.get_handle_at(scene_pos)
                if self.active_handle is not None:
                    self.resizing = True
                    self.original_rect = self.rect_item.rect()
                    return

            if self.rect_item and self.rect_item.sceneBoundingRect().contains(scene_pos):
                self.moving = True
                self.move_start_pos = scene_pos
                self.original_rect = self.rect_item.rect()
                return

            # Create new box if in annotation mode (either explicitly or through edit mode)
            if self.new_annotation_mode and (self.editing_mode or not self.video_annotator_window.tracker.is_tracking):
                self.drawing = True
                self.start_pos = scene_pos
                self.end_pos = self.start_pos
                self.clear_annotations()  # Clear any existing box
                self.rect_item = self.scene.addRect(
                    QRectF(self.start_pos, self.end_pos),
                    QPen(Qt.GlobalColor.red, 2),
                    QBrush(QColor(255, 0, 0, 50)))
                # If we're in edit mode, update the box color
                if self.editing_mode:
                    self.rect_item.setPen(QPen(Qt.GlobalColor.yellow, 2))
                    self.draw_resize_handles()
        elif event.button() == Qt.MouseButton.RightButton:
            if self.polygon_item and self.polygon_item.contains(scene_pos):
                menu = QMenu()
                delete_action = menu.addAction("Delete Polygon")
                selected_action = menu.exec(event.globalPosition().toPoint())
                if selected_action == delete_action:
                    self.scene.removeItem(self.polygon_item)
                    self.polygon_item = None
                    self.current_polygon_points = []
            return

    def enable_drawing(self):
        """Ensure proper state for drawing new boxes"""
        self.set_new_annotation_mode(True)
        self.setFocus()
    
    def mouseMoveEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        
        if not self.is_point_in_video(scene_pos):
            return
        
        if self.drawing:
            self.end_pos = scene_pos
            self.rect_item.setRect(QRectF(self.start_pos, self.end_pos).normalized())
        elif self.resizing and self.rect_item and self.active_handle is not None:
            rect = self.original_rect
            new_rect = rect
            
            if self.active_handle == 0:  # Top-left
                new_rect.setTopLeft(scene_pos)
            elif self.active_handle == 1:  # Top-right
                new_rect.setTopRight(scene_pos)
            elif self.active_handle == 2:  # Bottom-left
                new_rect.setBottomLeft(scene_pos)
            elif self.active_handle == 3:  # Bottom-right
                new_rect.setBottomRight(scene_pos)
            self.rect_item.setRect(new_rect.normalized())
            self.draw_resize_handles()
        elif self.moving and self.rect_item:
            delta = scene_pos - self.move_start_pos
            new_rect = self.original_rect.translated(delta)
            
            video_rect = self.video_pixmap_item.sceneBoundingRect()
            if video_rect.contains(new_rect):
                self.rect_item.setRect(new_rect)
                self.draw_resize_handles()
    
    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.drawing:
                self.drawing = False
                if self.rect_item.rect().width() > 0 and self.rect_item.rect().height() > 0:
                    self.bbox_selected = True
                    self.draw_resize_handles()
                    self.video_annotator_window.update_current_bbox_from_scene(self.rect_item.rect())
                else:
                    self.clear_annotations()
            elif self.resizing:
                self.resizing = False
                self.active_handle = None
                self.original_rect = None
                self.video_annotator_window.update_current_bbox_from_scene(self.rect_item.rect())
            elif self.moving:
                self.moving = False
                self.original_rect = None
                self.video_annotator_window.update_current_bbox_from_scene(self.rect_item.rect())

    
    def get_current_bbox(self):
        if self.polygon_mode:
            return None
        if not self.rect_item:
            return None
        return self.rect_item.rect()

    def get_current_polygon_points(self):
        if self.polygon_item:
            return [(point.x(), point.y()) for point in self.polygon_item.polygon()]
        return []
    
    def set_current_bbox(self, rect, color=Qt.GlobalColor.red, show_handles = None):
        self.clear_annotations()

        qcolor = QColor(color) if isinstance(color, Qt.GlobalColor) else color

        self.rect_item = self.scene.addRect(
            rect, 
            QPen(color, 2),
            QBrush(QColor(qcolor.red(), qcolor.green(), qcolor.blue(), 50))
        )
        self.bbox_selected = True

        if show_handles is None:
            show_handles = self.editing_mode

        if show_handles:
            self.draw_resize_handles()
        else:
            self.clear_resize_handles()

        if hasattr(self, 'current_label'):
            text = self.scene.addSimpleText(self.current_label)
            text.setBrush(QBrush(color))
            text.setPos(rect.topLeft())
            text.setZValue(1)


    def clear_current_bbox(self):
        if hasattr(self, 'rect_item') and self.rect_item:
            self.scene.removeItem(self.rect_item)
            self.rect_item = None
        if hasattr(self, 'handle_items') and self.handle_items:
            for handle in self.handle_items:
                self.scene.removeItem(handle)
            self.handle_items = []