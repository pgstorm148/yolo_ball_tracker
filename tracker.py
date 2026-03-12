import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Any, Tuple
from utils import iou, centroid

# Magic numbers
MAX_LOST_FRAMES = 30
MAX_HISTORY_LENGTH = 20
IOU_THRESHOLD = 0.1

class Tracker:
    """
    Multi-Object Tracker using IoU and centroid velocity extrapolation.
    Designed for lightweight tracking without a Re-ID network.
    """
    
    def __init__(self, max_lost: int = MAX_LOST_FRAMES, max_history: int = MAX_HISTORY_LENGTH):
        """
        Initialize the tracker.
        
        Args:
            max_lost: Maximum number of frames to keep a lost track before deleting.
            max_history: Maximum number of past positions to store for the trail.
        """
        self.next_id = 1
        self.tracks = {}  # {track_id: {bbox, centroid, age, lost_frames, history, velocity}}
        self.max_lost = max_lost
        self.max_history = max_history

    def update(self, detections: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        """
        Update tracks with new detections for a single frame.
        
        Args:
            detections: List of detection dicts {bbox, confidence, class_id}
            
        Returns:
            Dict of active tracks {track_id: track_info}
        """
        # Predict next positions for existing tracks based on velocity
        for track_id, track in self.tracks.items():
            if track['velocity'] is not None:
                vx, vy = track['velocity']
                # Predict new centroid
                cx, cy = track['centroid']
                pred_cx, pred_cy = cx + vx, cy + vy
                
                # Shift bbox
                x1, y1, x2, y2 = track['bbox']
                w, h = x2 - x1, y2 - y1
                pred_bbox = [pred_cx - w/2, pred_cy - h/2, pred_cx + w/2, pred_cy + h/2]
                
                track['predicted_bbox'] = pred_bbox
                track['predicted_centroid'] = (pred_cx, pred_cy)
            else:
                track['predicted_bbox'] = track['bbox']
                track['predicted_centroid'] = track['centroid']

        # If no detections, just increment lost counters
        if len(detections) == 0:
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id]['lost_frames'] += 1
                if self.tracks[track_id]['lost_frames'] > self.max_lost:
                    del self.tracks[track_id]
                else:
                    # Update current state to predicted state for occluded objects
                    self.tracks[track_id]['bbox'] = self.tracks[track_id]['predicted_bbox']
                    self.tracks[track_id]['centroid'] = self.tracks[track_id]['predicted_centroid']
                    self.tracks[track_id]['history'].append(self.tracks[track_id]['centroid'])
                    if len(self.tracks[track_id]['history']) > self.max_history:
                        self.tracks[track_id]['history'].pop(0)
            return self._get_active_tracks()

        # If no tracks, create new ones for all detections
        if len(self.tracks) == 0:
            for det in detections:
                self._create_track(det)
            return self._get_active_tracks()

        # Match detections to tracks using Hungarian algorithm on IoU cost matrix
        track_ids = list(self.tracks.keys())
        cost_matrix = np.zeros((len(track_ids), len(detections)), dtype=np.float32)
        
        for i, track_id in enumerate(track_ids):
            for j, det in enumerate(detections):
                # Use predicted bbox for IoU calculation to handle fast movement/occlusion
                cost_matrix[i, j] = 1.0 - iou(self.tracks[track_id]['predicted_bbox'], det['bbox'])

        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_tracks = set()
        matched_detections = set()
        
        for r, c in zip(row_ind, col_ind):
            # Check if match is valid (IoU > threshold)
            if cost_matrix[r, c] < (1.0 - IOU_THRESHOLD):
                track_id = track_ids[r]
                det = detections[c]
                self._update_track(track_id, det)
                matched_tracks.add(track_id)
                matched_detections.add(c)

        # Handle unmatched tracks (lost/occluded)
        for track_id in track_ids:
            if track_id not in matched_tracks:
                self.tracks[track_id]['lost_frames'] += 1
                if self.tracks[track_id]['lost_frames'] > self.max_lost:
                    del self.tracks[track_id]
                else:
                    # Extrapolate position
                    self.tracks[track_id]['bbox'] = self.tracks[track_id]['predicted_bbox']
                    self.tracks[track_id]['centroid'] = self.tracks[track_id]['predicted_centroid']
                    self.tracks[track_id]['history'].append(self.tracks[track_id]['centroid'])
                    if len(self.tracks[track_id]['history']) > self.max_history:
                        self.tracks[track_id]['history'].pop(0)

        # Handle unmatched detections (new objects)
        for j, det in enumerate(detections):
            if j not in matched_detections:
                self._create_track(det)

        return self._get_active_tracks()

    def _create_track(self, det: Dict[str, Any]):
        """Create a new track from a detection."""
        bbox = det['bbox']
        c = centroid(bbox)
        self.tracks[self.next_id] = {
            'bbox': bbox,
            'centroid': c,
            'age': 1,
            'lost_frames': 0,
            'history': [c],
            'velocity': None,
            'confidence': det['confidence']
        }
        self.next_id += 1

    def _update_track(self, track_id: int, det: Dict[str, Any]):
        """Update an existing track with a matched detection."""
        bbox = det['bbox']
        new_c = centroid(bbox)
        old_c = self.tracks[track_id]['centroid']
        
        # Calculate velocity (simple difference)
        vx = new_c[0] - old_c[0]
        vy = new_c[1] - old_c[1]
        
        # Smooth velocity if it already exists
        if self.tracks[track_id]['velocity'] is not None:
            old_vx, old_vy = self.tracks[track_id]['velocity']
            alpha = 0.5 # Smoothing factor
            vx = alpha * vx + (1 - alpha) * old_vx
            vy = alpha * vy + (1 - alpha) * old_vy
            
        self.tracks[track_id]['velocity'] = (vx, vy)
        self.tracks[track_id]['bbox'] = bbox
        self.tracks[track_id]['centroid'] = new_c
        self.tracks[track_id]['age'] += 1
        self.tracks[track_id]['lost_frames'] = 0
        self.tracks[track_id]['confidence'] = det['confidence']
        
        self.tracks[track_id]['history'].append(new_c)
        if len(self.tracks[track_id]['history']) > self.max_history:
            self.tracks[track_id]['history'].pop(0)

    def _get_active_tracks(self) -> Dict[int, Dict[str, Any]]:
        """Return tracks that are currently active (not lost for too long)."""
        # Return tracks that have been seen recently (e.g., lost_frames < 5)
        # This prevents ghost tracks from lingering on screen too long
        return {k: v for k, v in self.tracks.items() if v['lost_frames'] < 5}
