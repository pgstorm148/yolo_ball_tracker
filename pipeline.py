import cv2
import json
import time
import os
import numpy as np
from typing import List, Dict, Any
from detector import BallDetector
from tracker import Tracker
from utils import draw_bbox, draw_trail, assign_color, format_timestamp

# Magic numbers
DEFAULT_BATCH_SIZE = 4

class TrackingPipeline:
    """Main pipeline for processing video, detecting, tracking, and annotating."""
    
    def __init__(self, model_path: str, conf_threshold: float, batch_size: int = DEFAULT_BATCH_SIZE, device: str = 'auto'):
        """Initialize the pipeline components."""
        self.detector = BallDetector(model_path=model_path, conf_threshold=conf_threshold, device=device)
        self.tracker = Tracker()
        self.batch_size = batch_size
        
    def process_video(self, input_path: str, output_path: str):
        """
        Process the input video and save the annotated output.
        
        Args:
            input_path: Path to input video file.
            output_path: Path to save output video file.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")
            
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {input_path}")
            
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps == 0 or fps is None or np.isnan(fps):
            fps = 30.0 # Fallback
            
        # Setup VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"Processing {total_frames} frames at {fps} FPS...")
        print(f"Output will be saved to {output_path}")
        
        # Setup JSON log
        log_data = []
        log_path = os.path.splitext(output_path)[0] + '_log.json'
        
        frame_count = 0
        start_time = time.time()
        
        frames_batch = []
        frame_indices = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frames_batch.append(frame)
            frame_indices.append(frame_count)
            frame_count += 1
            
            # Process batch when full or at end of video
            if len(frames_batch) == self.batch_size or not ret:
                self._process_batch(frames_batch, frame_indices, fps, out, log_data)
                frames_batch = []
                frame_indices = []
                
                # Print progress
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                print(f"\rProcessed {frame_count}/{total_frames} frames | Speed: {current_fps:.1f} FPS", end="")
                
        # Process any remaining frames
        if len(frames_batch) > 0:
            self._process_batch(frames_batch, frame_indices, fps, out, log_data)
            
        elapsed = time.time() - start_time
        final_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"\nFinished processing {frame_count} frames in {elapsed:.2f}s ({final_fps:.1f} FPS)")
        
        cap.release()
        out.release()
        
        # Save JSON log
        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)
        print(f"Saved tracking log to {log_path}")
        
    def _process_batch(self, frames: List[np.ndarray], indices: List[int], fps: float, out: cv2.VideoWriter, log_data: List[Dict[str, Any]]):
        """Process a batch of frames: detect, track, annotate, and write."""
        # Run detection on batch
        batch_detections = self.detector.detect_batch(frames)
        
        # Update tracker and annotate sequentially for each frame in batch
        for i, (frame, frame_idx, detections) in enumerate(zip(frames, indices, batch_detections)):
            # Update tracker
            active_tracks = self.tracker.update(detections)
            
            # Prepare log entry
            timestamp_sec = frame_idx / fps
            frame_log = {
                'frame_id': frame_idx,
                'timestamp_sec': timestamp_sec,
                'tracks': []
            }
            
            # Annotate frame
            timestamp_str = format_timestamp(frame_idx, fps)
            cv2.putText(frame, timestamp_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Active Tracks: {len(active_tracks)}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            for track_id, track_info in active_tracks.items():
                bbox = track_info['bbox']
                conf = track_info.get('confidence', 0.0)
                centroid = track_info['centroid']
                history = track_info['history']
                
                color = assign_color(track_id)
                label = f"ID:{track_id} {conf:.2f}"
                
                # Draw trail and bbox
                frame = draw_trail(frame, history, color)
                frame = draw_bbox(frame, bbox, label, color)
                
                # Add to log
                frame_log['tracks'].append({
                    'track_id': track_id,
                    'bbox': bbox,
                    'confidence': conf,
                    'centroid': centroid
                })
                
            log_data.append(frame_log)
            out.write(frame)
