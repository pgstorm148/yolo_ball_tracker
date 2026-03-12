import cv2
import numpy as np
from typing import Tuple, List, Dict, Any

# Magic numbers
TRAIL_THICKNESS = 2
BBOX_THICKNESS = 2
FONT_SCALE = 0.5
FONT_THICKNESS = 1

def iou(box1: List[float], box2: List[float]) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - intersection_area

    if union_area == 0:
        return 0.0
    return intersection_area / union_area

def centroid(bbox: List[float]) -> Tuple[float, float]:
    """Calculate the centroid of a bounding box."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def assign_color(track_id: int) -> Tuple[int, int, int]:
    """Assign a consistent BGR color to a track ID."""
    np.random.seed(track_id)
    color = np.random.randint(0, 255, size=3).tolist()
    return tuple(color)

def draw_bbox(frame: np.ndarray, bbox: List[float], label: str, color: Tuple[int, int, int]) -> np.ndarray:
    """Draw a bounding box and label on a frame."""
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BBOX_THICKNESS)
    
    # Draw label background
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
    cv2.rectangle(frame, (x1, y1 - text_height - baseline), (x1 + text_width, y1), color, -1)
    
    # Draw text
    cv2.putText(frame, label, (x1, y1 - baseline), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)
    return frame

def draw_trail(frame: np.ndarray, history: List[Tuple[float, float]], color: Tuple[int, int, int]) -> np.ndarray:
    """Draw a trail line showing the history of a tracked object."""
    if len(history) < 2:
        return frame
    
    pts = np.array(history, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=TRAIL_THICKNESS)
    return frame

def format_timestamp(frame_num: int, fps: float) -> str:
    """Format a timestamp string from frame number and FPS."""
    total_seconds = frame_num / fps
    minutes = int(total_seconds // 60)
    seconds = int(total_seconds % 60)
    milliseconds = int((total_seconds - int(total_seconds)) * 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"
