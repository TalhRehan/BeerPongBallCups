"""
Beer Pong Ball & Cup Detection
--------------------------------
Performs beer pong ball and cup detection on videos using a Finetune YOLO model.
It loads a YOLO model from the local filesystem, processes a video, and saves
the output with annotated detections and statistics panel.


"""
import time
import shutil
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO


# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------
MODEL_DIR = Path("models")
VIDEO_DIR = Path("input_videos")
OUTPUT_DIR = Path("output_videos")

MODEL_PATH = MODEL_DIR / "best_yolo11s_augmented.pt"

# Create directories if they don't exist
MODEL_DIR.mkdir(exist_ok=True)
VIDEO_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Visualization settings
BOX_THICKNESS = 2
PANEL_ALPHA = 0.7
COLOR_CUP = (0, 255, 0)      # Green
COLOR_BALL = (0, 0, 255)     # Red
COLOR_PANEL = (40, 40, 40)   # Dark gray
COLOR_TEXT = (255, 255, 255) # White


# -------------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------------
def verify_model():
    """Check if model exists and load YOLO model."""
    print("Verifying YOLO model...")

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print("Please place your trained YOLO model in the 'models/' directory.")
        return None

    model_size = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Model found ({model_size:.2f} MB). Loading model...")

    model = YOLO(str(MODEL_PATH))
    print("Model loaded successfully.")
    print("Model Info:")
    print("  - Architecture: YOLOv11s")
    print("  - Classes: 2 (glass-cup, ball)")
    print("  - Input Size: 640x640\n")
    return model


def select_video():
    """Prompt user to select a video file from input_videos folder."""
    videos = list(VIDEO_DIR.glob("*.mp4"))
    if not videos:
        print(f"No video files found in {VIDEO_DIR.resolve()}.")
        print("Please add your input video(s) and rerun the script.")
        return None

    print("Available videos for processing:")
    for idx, vid in enumerate(videos, 1):
        print(f" [{idx}] {vid.name}")

    while True:
        try:
            choice = int(input("\nSelect video number to process: "))
            if 1 <= choice <= len(videos):
                return videos[choice - 1]
        except ValueError:
            pass
        print("Invalid selection. Please try again.")


def draw_custom_detections(frame, boxes, stats):
    """Render bounding boxes and overlay detection stats panel."""
    h, _ = frame.shape[:2]

    # Draw bounding boxes
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls = int(box.cls[0])
        color = COLOR_CUP if cls == 0 else COLOR_BALL
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)

    # Info panel
    panel_width, panel_height = 220, 65
    panel_x, panel_y = 10, h - panel_height - 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_width, panel_y + panel_height),
                  COLOR_PANEL, -1)
    cv2.addWeighted(overlay, PANEL_ALPHA, frame, 1 - PANEL_ALPHA, 0, frame)
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + panel_width, panel_y + panel_height),
                  (100, 100, 100), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    y_offset = panel_y + 20
    cv2.circle(frame, (panel_x + 15, y_offset - 3), 5, COLOR_CUP, -1)
    cv2.putText(frame,
                f"Cups: {stats['cups']}  Conf: {stats['cups_conf']:.2f}",
                (panel_x + 25, y_offset),
                font, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)

    y_offset += 22
    cv2.circle(frame, (panel_x + 15, y_offset - 3), 5, COLOR_BALL, -1)
    cv2.putText(frame,
                f"Ball: {stats['balls']}  Conf: {stats['balls_conf']:.2f}",
                (panel_x + 25, y_offset),
                font, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)

    return frame


def process_video(model, input_path):
    """Run YOLO inference on the given video."""
    output_path = OUTPUT_DIR / f"detected_{input_path.name}"

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {input_path}")
        return None

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    print(f"\nProcessing: {input_path.name}")
    print("-" * 70)

    start_time = time.time()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        results = model.track(frame, conf=0.2, iou=0.5, persist=True,
                              tracker="botsort.yaml", verbose=False)
        boxes = results[0].boxes

        cups_conf = [float(box.conf[0]) for box in boxes if int(box.cls[0]) == 0]
        balls_conf = [float(box.conf[0]) for box in boxes if int(box.cls[0]) == 1]

        stats = {
            "cups": len(cups_conf),
            "cups_conf": np.mean(cups_conf) if cups_conf else 0.0,
            "balls": len(balls_conf),
            "balls_conf": np.mean(balls_conf) if balls_conf else 0.0,
        }

        frame = draw_custom_detections(frame, boxes, stats)
        out.write(frame)

        if frame_idx % 100 == 0:
            progress = (frame_idx / total_frames) * 100
            elapsed = time.time() - start_time
            eta = (elapsed / frame_idx) * (total_frames - frame_idx)
            print(f"Progress: {progress:.1f}% | Frame {frame_idx}/{total_frames} | ETA: {eta:.0f}s")

    cap.release()
    out.release()

    elapsed = time.time() - start_time
    print("\nProcessing Complete.")
    print(f"Time: {elapsed/60:.2f} min")
    print(f"Speed: {total_frames/elapsed:.1f} FPS")
    print(f"Output saved to: {output_path.resolve()}")

    return output_path


# -------------------------------------------------------------------------
# Main Execution
# -------------------------------------------------------------------------
if __name__ == "__main__":
    model = verify_model()
    if model is None:
        raise SystemExit("Model not found. Please add it to 'models/' directory.")

    video_path = select_video()
    if not video_path:
        raise SystemExit("No video selected or found.")

    process_video(model, video_path)
    print("\nDone. Check the 'output_videos/' folder for results.")

"""
Open the terminal navigate to "BeerPongBallCups" directory
Make sure Virtual Environment is Active 
Install libraries "pip install -r requirements.txt" 

Run Command : "python beer_pong_detection.py"


"""