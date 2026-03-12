# Basketball Tracking System

A real-time object detection and tracking system designed to process basketball game footage. It detects the basketball frame-by-frame, tracks its identity, handles occlusions, and outputs annotated video with bounding boxes, tracking IDs, timestamps, and motion trails.

## Architecture

```text
[Input Video] -> (Batching) -> [YOLOv8 Detector] -> [IoU + Centroid Tracker] -> (Annotation) -> [Output Video + JSON Log]
                                     |                        |
                               (Finds BBoxes)      (Matches IDs, Predicts Occlusions)
```

## Installation

1. Ensure you have Python 3.10+ installed.
2. Install the required dependencies:

```bash
pip install ultralytics opencv-python numpy scipy
```

## Usage

### Running in Google Colab
This project is fully compatible with Google Colab. To run it there:

1. Open a new [Google Colab Notebook](https://colab.research.google.com/).
2. Upload all the `.py` files from this project into the Colab file explorer (the folder icon on the left sidebar).
3. Create a new cell and install the dependencies:
   ```python
   !pip install ultralytics opencv-python numpy scipy
   ```
4. Generate the demo video:
   ```python
   !python demo_generator.py
   ```
5. Run the tracking pipeline:
   ```python
   !python run.py --input demo_input.mp4 --output output_tracked.mp4 --conf 0.1
   ```
6. View the output video directly in Colab by creating a new cell with:
   ```python
   from IPython.display import Video
   Video("output_tracked.mp4", embed=True, width=640)
   ```

### 1. Generate a Demo Video (Local)
If you don't have real game footage, you can generate a synthetic test video:
```bash
python demo_generator.py
```
This will create `demo_input.mp4` with bouncing balls and occlusions.

### 2. Run the Tracker
Process a video using the CLI:
```bash
python run.py --input demo_input.mp4 --output output_tracked.mp4 --conf 0.1
```
*(Note: For the synthetic demo video, you may need a low confidence threshold like 0.1 since YOLO is trained on real photos. For real footage, the default 0.3 works well.)*

**CLI Arguments:**
- `--input`: Path to input video (required)
- `--output`: Path to output video (default: `output_tracked.mp4`)
- `--model`: YOLO model path (default: `yolov8n.pt`)
- `--conf`: Confidence threshold (default: `0.3`)
- `--batch-size`: Frames per batch (default: `4`)
- `--device`: 'cpu' or 'cuda' (default: `auto`)

## Key Design Decisions

- **IoU-based tracking vs DeepSORT:** For tracking a single class (basketballs) where visual features don't vary drastically between instances, a lightweight IoU + centroid velocity tracker is much faster and more efficient than running a heavy Re-ID network like DeepSORT.
- **Batch processing:** Processing frames in batches maximizes GPU/CPU utilization during YOLO inference, significantly improving throughput.
- **Occlusion handling:** When a ball is occluded (e.g., passes behind a player), the tracker uses linear velocity extrapolation (a simplified Kalman filter approach) to predict its position. This allows the system to maintain the track ID when the ball reappears.

## Sample Output

The system produces two outputs:
1. **Annotated Video (`output_tracked.mp4`):** Contains bounding boxes, track IDs, confidence scores, motion trails (last 20 positions), and a timestamp overlay.
2. **JSON Log (`output_tracked_log.json`):** A structured log containing frame-by-frame data for downstream analytics:
   ```json
   {
     "frame_id": 10,
     "timestamp_sec": 0.333,
     "tracks": [
       {
         "track_id": 1,
         "bbox": [100.0, 150.0, 120.0, 170.0],
         "confidence": 0.85,
         "centroid": [110.0, 160.0]
       }
     ]
   }
   ```

## Potential Improvements

- **Kalman Filter:** Replace the simple linear velocity extrapolation with a full Kalman filter for more robust trajectory prediction, especially during complex bounces.
- **Re-ID Embeddings:** If tracking multiple players alongside the ball, integrating a lightweight Re-ID model (like OSNet) would help maintain identities across long occlusions.
- **Transformer-based Detector:** Explore models like RT-DETR for potentially better detection accuracy on small, fast-moving objects like basketballs.
