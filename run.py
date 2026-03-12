import argparse
import sys
import os
from pipeline import TrackingPipeline

def main():
    parser = argparse.ArgumentParser(
        description="Real-time Basketball Detection and Tracking System",
        epilog="Example: python run.py --input game.mp4 --output tracked.mp4 --conf 0.4"
    )
    
    parser.add_argument("--input", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default="output_tracked.mp4", help="Path to output video")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLOv8 model weights")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold for detection")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of frames to process in a batch")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Device to run inference on")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"Error: Input video '{args.input}' does not exist.", file=sys.stderr)
        sys.exit(1)
        
    print("Initializing Basketball Tracker...")
    print(f"Model: {args.model}")
    print(f"Confidence Threshold: {args.conf}")
    print(f"Batch Size: {args.batch_size}")
    
    try:
        pipeline = TrackingPipeline(
            model_path=args.model,
            conf_threshold=args.conf,
            batch_size=args.batch_size,
            device=args.device
        )
        pipeline.process_video(args.input, args.output)
        print("Processing complete!")
    except Exception as e:
        print(f"Error during processing: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
