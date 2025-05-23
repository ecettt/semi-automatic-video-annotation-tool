from dataclasses import dataclass
from typing import Dict, List, Tuple, Union
import numpy as np

@dataclass
class BoundingBox:
    x: int
    y: int
    width: int
    height: int
    label: str = ""

    def to_xywh(self):
        return (self.x, self.y, self.width, self.height)
    
    def to_xyxy(self):
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    @classmethod
    def from_xyxy(cls, x1, y1, x2, y2, label=""):
        return cls(x1, y1, x2 - x1, y2 - y1, label)

class SegmentationMask:
    def __init__(self, mask: np.ndarray, label: str = "", segmentation=None, bbox=None, area=None, category_id=None):
        self.mask = mask
        self.label = label
        self.segmentation = segmentation
        self.bbox = bbox
        self.area = area
        self.category_id = category_id

@dataclass
class PolygonAnnotation:
    points: List[Tuple[float, float]]
    label: str = ""


    
class VideoAnnotations:
    def __init__(self):
        self.keyframes: Dict[int, List[BoundingBox]] = {}
        self.segmentation_keyframes: Dict[int, List[SegmentationMask]] = {}  # new
        self.polygon_keyframes: Dict[int, List[PolygonAnnotation]] = {}
        self.current_label = ""  # Default label
        self.interpolated_frames: Dict[int, List[BoundingBox]] = {}
        self.tracked_frames: Dict[int, List[BoundingBox]] = {}

    def set_label(self, label_name):
        self.current_label = label_name
    
    def add_keyframe(self, frame_num: int, bboxes: List[BoundingBox]):
        """Add or update keyframe annotations with proper label handling"""
        if frame_num not in self.keyframes:
            self.keyframes[frame_num] = []
        
        # Clear existing annotations for this frame
        self.keyframes[frame_num].clear()
        
        # Add new bounding boxes with current label
        for bbox in bboxes:
            # Create new bbox with current label
            labeled_bbox = BoundingBox(
                x=bbox.x,
                y=bbox.y,
                width=bbox.width,
                height=bbox.height,
                label=bbox.label  # Apply current label
            )
            self.keyframes[frame_num].append(labeled_bbox)
        
        # self._update_interpolations()

    def add_segmentation_frame(self, frame_num: int, masks: List[SegmentationMask]):
        """Add or update segmentation masks for a keyframe"""
        self.segmentation_keyframes[frame_num] = masks

    def add_polygon_keyframe(self, frame_idx: int, points: List[Tuple[float, float]], label: str):
        if frame_idx not in self.polygon_keyframes:
            self.polygon_keyframes[frame_idx] = []
        self.polygon_keyframes[frame_idx].append(PolygonAnnotation(points=points, label=label))

    def _update_interpolations(self):
        """Update interpolated frames between keyframes with labels"""
        self.interpolated_frames.clear()
        
        if len(self.keyframes) < 2:
            return
        
        sorted_frames = sorted(self.keyframes.keys())
        
        for i in range(len(sorted_frames) - 1):
            start_frame = sorted_frames[i]
            end_frame = sorted_frames[i + 1]
            
            start_boxes = self.keyframes[start_frame]
            end_boxes = self.keyframes[end_frame]
            
            if not start_boxes or not end_boxes:
                continue
                
            # Interpolate each box separately (assuming matching indices)
            for box_idx in range(min(len(start_boxes), len(end_boxes))):
                start_box = start_boxes[box_idx]
                end_box = end_boxes[box_idx]
                
                # Only interpolate boxes with the same label
                if start_box.label != end_box.label:
                    continue
                    
                for frame in range(start_frame + 1, end_frame):
                    alpha = (frame - start_frame) / (end_frame - start_frame)
                    
                    x = int(np.round((1 - alpha) * start_box.x + alpha * end_box.x))
                    y = int(np.round((1 - alpha) * start_box.y + alpha * end_box.y))
                    width = int(np.round((1 - alpha) * start_box.width + alpha * end_box.width))
                    height = int(np.round((1 - alpha) * start_box.height + alpha * end_box.height))
                    
                    # Create new interpolated box with the same label
                    interpolated_box = BoundingBox(
                        x=x,
                        y=y,
                        width=width,
                        height=height,
                        label=start_box.label  # Preserve label
                    )
                    
                    if frame not in self.interpolated_frames:
                        self.interpolated_frames[frame] = []
                    self.interpolated_frames[frame].append(interpolated_box)
    
    def add_tracked_frame(self, frame_number: int, bbox: BoundingBox):
        """Add a tracked bounding box with label"""
        # Preserve the original label if the box has one
        tracked_bbox = BoundingBox(
            x=bbox.x,
            y=bbox.y,
            width=bbox.width,
            height=bbox.height,
            label=getattr(bbox, 'label', self.current_label)  # Use existing or current label
        )
        self.tracked_frames[frame_number] = [tracked_bbox]

    def get_annotations_for_frame(self, frame_number: int) -> List[Union[BoundingBox, SegmentationMask]]:
        results = []
        if frame_number in self.keyframes:
            results.extend(self.keyframes[frame_number])
        if frame_number in self.segmentation_keyframes:
            results.extend(self.segmentation_keyframes[frame_number])
        if frame_number in self.interpolated_frames:
            results.extend(self.interpolated_frames[frame_number])
        if frame_number in self.tracked_frames:
            results.extend(self.tracked_frames[frame_number])
        return results
    
    def get_last_keyframe_before(self, frame_number: int) -> Tuple[int, List[BoundingBox]]:
        """Get the last keyframe before the given frame number"""
        prev_frames = [f for f in self.keyframes.keys() if f < frame_number]
        if not prev_frames:
            return None, None
        last_frame = max(prev_frames)
        return last_frame, self.keyframes[last_frame]