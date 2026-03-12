import cv2
import numpy as np
import math
import os

def generate_demo_video(output_path: str = 'demo_input.mp4', duration_sec: int = 5, fps: int = 30, width: int = 640, height: int = 480):
    """
    Generate a synthetic test video with bouncing balls and occlusions.
    
    Args:
        output_path: Path to save the generated video.
        duration_sec: Duration of the video in seconds.
        fps: Frames per second.
        width: Video width.
        height: Video height.
    """
    print(f"Generating synthetic demo video: {output_path}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    total_frames = duration_sec * fps
    
    # Ball 1 properties
    b1_r = 15
    b1_x, b1_y = 50, 50
    b1_vx, b1_vy = 8, 5
    b1_color = (0, 165, 255) # Orange in BGR
    
    # Ball 2 properties
    b2_r = 12
    b2_x, b2_y = width - 50, height - 50
    b2_vx, b2_vy = -6, -9
    b2_color = (255, 255, 255) # White
    
    # Occlusion rectangle
    occ_x1, occ_y1 = width // 2 - 40, 0
    occ_x2, occ_y2 = width // 2 + 40, height
    occ_color = (100, 100, 100) # Grey
    
    gravity = 0.5
    
    for i in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Update Ball 1
        b1_vy += gravity
        b1_x += b1_vx
        b1_y += b1_vy
        
        # Bounce Ball 1
        if b1_x - b1_r < 0 or b1_x + b1_r > width:
            b1_vx *= -1
            b1_x = max(b1_r, min(width - b1_r, b1_x))
        if b1_y + b1_r > height:
            b1_vy *= -0.85 # Dampen
            b1_y = height - b1_r
            
        # Update Ball 2
        b2_vy += gravity
        b2_x += b2_vx
        b2_y += b2_vy
        
        # Bounce Ball 2
        if b2_x - b2_r < 0 or b2_x + b2_r > width:
            b2_vx *= -1
            b2_x = max(b2_r, min(width - b2_r, b2_x))
        if b2_y + b2_r > height:
            b2_vy *= -0.9 # Dampen
            b2_y = height - b2_r
            
        # Draw balls
        cv2.circle(frame, (int(b1_x), int(b1_y)), b1_r, b1_color, -1)
        cv2.circle(frame, (int(b2_x), int(b2_y)), b2_r, b2_color, -1)
        
        # Draw occlusion (simulating a pole or player passing in front)
        cv2.rectangle(frame, (occ_x1, occ_y1), (occ_x2, occ_y2), occ_color, -1)
        
        out.write(frame)
        
    out.release()
    print(f"Demo video generated successfully ({total_frames} frames).")

if __name__ == "__main__":
    generate_demo_video()
