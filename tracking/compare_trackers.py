#!/usr/bin/env python3
"""
Comparaison visuelle des métriques des 3 trackers
DeepSORT, ByteTrack, BOTSORT
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime

# Import trackers
from trackers.deep_sort_tracker import DeepSORTTracker
from trackers.byte_tracker import ByteTracker
from trackers.botsort_tracker import BOTSORTTracker

class TrackerComparator:
    def __init__(self):
        self.trackers = {
            'DeepSORT': DeepSORTTracker(
                max_dist=0.2,
                min_confidence=0.3,
                max_iou_distance=0.7,
                max_age=70,
                n_init=3,
                nn_budget=100
            ),
            'ByteTrack': ByteTracker(
                track_thresh=0.5,
                track_buffer=30,
                match_thresh=0.8
            ),
            'BOTSORT': BOTSORTTracker(
                track_thresh=0.5,
                track_buffer=30,
                match_thresh=0.8
            )
        }
        
        self.metrics = {
            'DeepSORT': {'tracks': 0, 'fps': 0, 'memory': 0, 'accuracy': 0},
            'ByteTrack': {'tracks': 0, 'fps': 0, 'memory': 0, 'accuracy': 0},
            'BOTSORT': {'tracks': 0, 'fps': 0, 'memory': 0, 'accuracy': 0}
        }
        
        self.frame_count = 0
        self.start_time = time.time()
        
    def generate_test_detections(self, frame_num):
        """Génère des détections de test qui simulent un mouvement"""
        base_x = 100 + (frame_num * 5) % 400  # Mouvement horizontal
        base_y = 150 + (frame_num * 3) % 200  # Mouvement vertical
        
        detections = [
            # Objet principal qui bouge
            [base_x, base_y, base_x + 80, base_y + 120, 0.85, 0],
            # Objet secondaire
            [300, 200, 380, 280, 0.75, 1],
            # Objet qui apparaît/disparaît
            [500, 100, 580, 180, 0.9, 2] if frame_num % 30 < 15 else None
        ]
        
        # Filtrer les détections None
        return [d for d in detections if d is not None]
    
    def calculate_metrics(self, tracker_name, tracks, processing_time):
        """Calcule les métriques pour un tracker"""
        fps = 1.0 / processing_time if processing_time > 0 else 0
        
        # Calcul de l'accuracy basé sur la stabilité des tracks
        accuracy = min(1.0, len(tracks) / 3.0) if tracks else 0
        
        # Estimation de la mémoire (simplifiée)
        memory = len(tracks) * 100  # 100 bytes par track
        
        self.metrics[tracker_name] = {
            'tracks': len(tracks),
            'fps': fps,
            'memory': memory,
            'accuracy': accuracy
        }
    
    def display_metrics_table(self):
        """Affiche un tableau des métriques dans le terminal"""
        print("\n" + "="*80)
        print("📊 COMPARAISON DES MÉTRIQUES DES TRACKERS")
        print("="*80)
        
        # En-têtes
        headers = ["Tracker", "Tracks", "FPS", "Memory (KB)", "Accuracy (%)"]
        header_format = "{:<12} {:<8} {:<8} {:<12} {:<12}"
        
        print(header_format.format(*headers))
        print("-" * 80)
        
        # Données
        for tracker_name in ['DeepSORT', 'ByteTrack', 'BOTSORT']:
            metrics = self.metrics[tracker_name]
            row = [
                tracker_name,
                metrics['tracks'],
                f"{metrics['fps']:.1f}",
                f"{metrics['memory']/1024:.1f}",
                f"{metrics['accuracy']*100:.1f}%"
            ]
            print(header_format.format(*row))
        
        print("-" * 80)
        
        # Résumé
        print("\n📈 RÉSUMÉ:")
        best_fps = max(self.metrics.values(), key=lambda x: x['fps'])
        best_accuracy = max(self.metrics.values(), key=lambda x: x['accuracy'])
        most_tracks = max(self.metrics.values(), key=lambda x: x['tracks'])
        
        for name, metrics in self.metrics.items():
            if metrics == best_fps:
                print(f"🏆 {name}: Meilleur FPS ({metrics['fps']:.1f})")
            if metrics == best_accuracy:
                print(f"🎯 {name}: Meilleure précision ({metrics['accuracy']*100:.1f}%)")
            if metrics == most_tracks:
                print(f"📊 {name}: Plus de tracks ({metrics['tracks']})")
    
    def display_realtime_metrics(self):
        """Affiche les métriques en temps réel"""
        print("\n🔄 MÉTRIQUES EN TEMPS RÉEL:")
        print("="*50)
        
        for tracker_name in ['DeepSORT', 'ByteTrack', 'BOTSORT']:
            metrics = self.metrics[tracker_name]
            print(f"\n{tracker_name}:")
            print(f"  📊 Tracks actifs: {metrics['tracks']}")
            print(f"  ⚡ FPS: {metrics['fps']:.1f}")
            print(f"  💾 Mémoire: {metrics['memory']/1024:.1f} KB")
            print(f"  🎯 Précision: {metrics['accuracy']*100:.1f}%")
    
    def run_comparison(self, num_frames=100):
        """Exécute la comparaison des trackers"""
        print(f"🚀 Démarrage de la comparaison sur {num_frames} frames...")
        print(f"⏰ {datetime.now().strftime('%H:%M:%S')}")
        
        for frame_num in range(num_frames):
            # Créer une frame de test
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Générer des détections de test
            detections = self.generate_test_detections(frame_num)
            
            # Tester chaque tracker
            for tracker_name, tracker in self.trackers.items():
                start_time = time.time()
                
                # Mettre à jour le tracker
                tracks = tracker.update(detections, frame)
                
                processing_time = time.time() - start_time
                
                # Calculer les métriques
                self.calculate_metrics(tracker_name, tracks, processing_time)
            
            # Afficher les métriques toutes les 20 frames
            if frame_num % 20 == 0:
                self.display_realtime_metrics()
                print(f"\n📈 Frame {frame_num}/{num_frames}")
                print("-" * 50)
            
            # Petite pause pour simuler le temps réel
            time.sleep(0.01)
        
        # Afficher le tableau final
        self.display_metrics_table()
        
        # Calculer le temps total
        total_time = time.time() - self.start_time
        print(f"\n⏱️  Temps total: {total_time:.2f} secondes")
        print(f"📊 Frames traitées: {num_frames}")
        print(f"⚡ FPS moyen: {num_frames/total_time:.1f}")

def main():
    """Fonction principale"""
    print("🎯 COMPARATEUR DE TRACKERS")
    print("="*50)
    print("Comparaison des performances de DeepSORT, ByteTrack et BOTSORT")
    print("="*50)
    
    # Créer le comparateur
    comparator = TrackerComparator()
    
    # Lancer la comparaison
    try:
        comparator.run_comparison(num_frames=100)
    except KeyboardInterrupt:
        print("\n⏹️  Comparaison interrompue par l'utilisateur")
        comparator.display_metrics_table()
    except Exception as e:
        print(f"\n❌ Erreur lors de la comparaison: {e}")
        comparator.display_metrics_table()

if __name__ == "__main__":
    main() 