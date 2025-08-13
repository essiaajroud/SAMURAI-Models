import numpy as np
import time
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
from .base_tracker import BaseTracker

class DeepSORTTracker(BaseTracker):
    def __init__(self, max_dist=0.2, min_confidence=0.3,
                 max_iou_distance=0.7, max_age=70, n_init=3, nn_budget=100):
        super().__init__()
        self.max_dist = max_dist
        self.min_confidence = min_confidence
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.tracks = []
        self.next_id = 1
        self.track_history = {}
        self.disappeared = defaultdict(int)
        
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate IoU between two bounding boxes"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
        
    def _get_centroid(self, bbox):
        """Get centroid of bounding box"""
        return [(bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2]
        
    def _match_detections(self, detections):
        """
        Association des détections aux tracks existants en utilisant IoU
        """
        if not self.tracks:
            return [], [], list(range(len(detections)))
            
        if not detections:
            return [], list(range(len(self.tracks))), []
            
        # Matrice de coût basée sur IoU
        cost_matrix = np.zeros((len(self.tracks), len(detections)))
        
        for t, track in enumerate(self.tracks):
            track_bbox = track['bbox']
            for d, detection in enumerate(detections):
                det_bbox = detection[:4]
                iou = self._calculate_iou(track_bbox, det_bbox)
                cost_matrix[t, d] = 1 - iou  # Coût = 1 - IoU
                
        # Hungarian algorithm pour l'association optimale
        if cost_matrix.size > 0:
            track_indices, det_indices = linear_sum_assignment(cost_matrix)
        else:
            track_indices, det_indices = [], []

        matches = []
        unmatched_tracks = list(range(len(self.tracks)))
        unmatched_detections = list(range(len(detections)))

        for track_idx, det_idx in zip(track_indices, det_indices):
            if cost_matrix[track_idx, det_idx] > self.max_dist:
                continue
            matches.append((track_idx, det_idx))
            if track_idx in unmatched_tracks:
                unmatched_tracks.remove(track_idx)
            if det_idx in unmatched_detections:
                unmatched_detections.remove(det_idx)

        return matches, unmatched_tracks, unmatched_detections

    def update(self, detections, frame):
        """
        Mise à jour des tracks avec les nouvelles détections
        Args:
            detections: liste de [x1, y1, x2, y2, confidence, class_id]
            frame: image courante
        """
        start_time = time.time()
        
        # Filtrer les détections par confiance
        detections = [det for det in detections if det[4] >= self.min_confidence]
        
        # Faire correspondre les détections aux tracks existants
        matched, unmatched_tracks, unmatched_detections = self._match_detections(detections)
        
        # Mettre à jour les tracks appariés
        for track_idx, det_idx in matched:
            det = detections[det_idx]
            self.tracks[track_idx].update({
                'bbox': det[:4],
                'confidence': det[4],
                'class_id': det[5]
            })
            self.disappeared[self.tracks[track_idx]['track_id']] = 0
        
        # Créer de nouveaux tracks pour les détections non appariées
        for det_idx in unmatched_detections:
            det = detections[det_idx]
            new_track = {
                'track_id': self.next_id,
                'bbox': det[:4],
                'confidence': det[4],
                'class_id': det[5]
            }
            self.tracks.append(new_track)
            self.disappeared[self.next_id] = 0
            self.track_history[self.next_id] = []
            self.next_id += 1
        
        # Mettre à jour ou supprimer les tracks non appariés
        current_tracks = []
        for track in self.tracks:
            track_id = track['track_id']
            if track_id not in [t['track_id'] for t in current_tracks]:
                self.disappeared[track_id] += 1
                
                if self.disappeared[track_id] <= self.max_age:
                    # Sauvegarder l'historique du track
                    centroid = self._get_centroid(track['bbox'])
                    if track_id in self.track_history:
                        self.track_history[track_id].append(centroid)
                    else:
                        self.track_history[track_id] = [centroid]
                    current_tracks.append(track)
        
        self.tracks = current_tracks
        return self.tracks
        
    def reset(self):
        """
        Réinitialise l'état du tracker
        """
        self.tracks = []
        self.next_id = 1
        self.track_history = {}
        self.disappeared = defaultdict(int)
