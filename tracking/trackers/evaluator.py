"""
Tracker comparison and evaluation utilities
"""
import numpy as np
from collections import defaultdict

class TrackerEvaluator:
    def __init__(self):
        self.metrics = defaultdict(list)
        self.current_frame = 0
        
    def evaluate_frame(self, trackers, ground_truth=None):
        """
        Evaluate tracking performance for all trackers on current frame
        Args:
            trackers: Dict of {tracker_name: tracker_instance}
            ground_truth: Optional ground truth for frame
        """
        self.current_frame += 1
        
        # Collect metrics from each tracker
        for name, tracker in trackers.items():
            metrics = tracker.get_metrics()
            for metric_name, value in metrics.items():
                self.metrics[f"{name}_{metric_name}"].append(value)
                
    def get_summary(self):
        """Return summary of tracker performance"""
        summary = {}
        for metric_name, values in self.metrics.items():
            summary[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        return summary
        
    def get_recommendation(self):
        """
        Analyze metrics and return recommended tracker
        Returns:
            tuple: (recommended_tracker, reason)
        """
        trackers = set()
        for metric_name in self.metrics:
            tracker_name = metric_name.split('_')[0]
            trackers.add(tracker_name)
            
        scores = defaultdict(float)
        for tracker in trackers:
            # Weighted metric scores
            mota = np.mean(self.metrics[f"{tracker}_MOTA"])
            motp = np.mean(self.metrics[f"{tracker}_MOTP"])
            idf1 = np.mean(self.metrics[f"{tracker}_IDF1"])
            id_sw = np.mean(self.metrics[f"{tracker}_ID_SW"])
            
            # Calculate overall score (customize weights based on your priorities)
            scores[tracker] = (
                0.4 * mota +      # Accuracy is important
                0.2 * motp +      # Precision is moderately important
                0.3 * idf1 +      # ID consistency is important
                -0.1 * id_sw      # Penalize ID switches
            )
            
        best_tracker = max(scores.items(), key=lambda x: x[1])
        
        # Generate reason
        reasons = []
        if best_tracker[0] == "DeepSORT":
            reasons.append("Meilleure précision dans le suivi des objets")
            reasons.append("Moins de changements d'ID")
        elif best_tracker[0] == "ByteTrack":
            reasons.append("Meilleure performance sur les objets à faible confiance")
            reasons.append("Bon équilibre entre précision et vitesse")
        elif best_tracker[0] == "BOTSORT":
            reasons.append("Meilleure gestion des occlusions")
            reasons.append("Plus robuste dans les scènes complexes")
            
        return best_tracker[0], reasons
