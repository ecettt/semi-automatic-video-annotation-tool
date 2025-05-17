import cv2
from typing import Tuple

class VideoTracker:
    def __init__(self):
        self.tracker = None
        self.initial_frame = None
        self.initial_bbox = None
        self.is_tracking = False
        self.last_bbox = None

    def create_tracker(self):
        try:
            return cv2.legacy.TrackerCSRT_create()
        except AttributeError as e:
            raise RuntimeError(e)

    def initialize(self, frame, bbox: Tuple[int, int, int, int]):
        self.tracker = self.create_tracker()
        self.initial_frame = frame.copy()
        self.initial_bbox = bbox
        self.is_tracking = True
        return self.tracker.init(frame, bbox)

    def update(self, frame) -> Tuple[bool, Tuple[int, int, int, int]]:
        if not self.is_tracking or self.tracker is None:
            return False, None
        
        success, bbox = self.tracker.update(frame)
        if success:
            self.last_bbox = bbox
        if not success:
            self.is_tracking = False
            
        return success, bbox

    def get_last_bbox(self):
        return self.last_bbox

    def reset(self):
        """Reset the tracker"""
        self.tracker = None
        self.initial_frame = None
        self.initial_bbox = None
        self.is_tracking = False