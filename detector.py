import os
import numpy as np
from typing import List, Dict, Any, Union
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# Magic numbers
SPORTS_BALL_CLASS_ID = 32

class BallDetector:
    """YOLOv8 wrapper for detecting sports balls."""
    
    def __init__(self, model_path: str = 'yolov8n.pt', conf_threshold: float = 0.3, device: str = 'auto'):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to the YOLOv8 model weights.
            conf_threshold: Minimum confidence score to keep a detection.
            device: Device to run on ('cpu', 'cuda', or 'auto').
        """
        if YOLO is None:
            raise ImportError("ultralytics package is not installed. Run 'pip install ultralytics'")
            
        self.conf_threshold = conf_threshold
        
        # Determine device
        if device == 'auto':
            import torch
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Loading YOLO model from {model_path} on {self.device}...")
        try:
            self.model = YOLO(model_path)
            # Send model to device
            self.model.to(self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from {model_path}: {e}")

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run inference on a single frame.
        
        Args:
            frame: Input image as a numpy array (BGR format).
            
        Returns:
            List of detections, each a dict with 'bbox', 'confidence', and 'class_id'.
        """
        # Run inference, filtering for sports ball (class 32 in COCO)
        results = self.model(frame, classes=[SPORTS_BALL_CLASS_ID], conf=self.conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class_id': cls_id
                })
                
        return detections
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Dict[str, Any]]]:
        """
        Run inference on a batch of frames.
        
        Args:
            frames: List of input images.
            
        Returns:
            List of lists of detections.
        """
        results = self.model(frames, classes=[SPORTS_BALL_CLASS_ID], conf=self.conf_threshold, verbose=False)
        
        batch_detections = []
        for result in results:
            detections = []
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'class_id': cls_id
                })
            batch_detections.append(detections)
            
        return batch_detections
