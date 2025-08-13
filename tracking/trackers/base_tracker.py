"""
Base class for all trackers in the system.
"""
from abc import ABC, abstractmethod

class BaseTracker(ABC):
    def __init__(self):
        self.tracks = []
        self.track_history = {}
        self.metrics = {
            'MOTA': 0.0,  # Multiple Object Tracking Accuracy
            'MOTP': 0.0,  # Multiple Object Tracking Precision
            'IDF1': 0.0,  # ID F1 Score
            'IDR': 0.0,   # ID Recall
            'IDP': 0.0,   # ID Precision
            'FP': 0,      # False Positives
            'FN': 0,      # False Negatives
            'ID_SW': 0,   # ID Switches
            'MT': 0,      # Mostly Tracked
            'PT': 0,      # Partially Tracked
            'ML': 0       # Mostly Lost
        }

    @abstractmethod
    def update(self, detections, frame):
        """
        Update tracker with new detections
        Args:
            detections: List of detections in format [x1,y1,x2,y2,conf,cls]
            frame: Current frame
        Returns:
            tracks: Updated tracks
        """
        pass

    @abstractmethod
    def reset(self):
        """Reset tracker state"""
        pass

    def get_metrics(self):
        """Return current tracking metrics"""
        return self.metrics

    def update_metrics(self, gt_tracks=None):
        """
        Update tracking metrics using ground truth if available
        Args:
            gt_tracks: Ground truth tracks for evaluation
        """
        pass
