"""
strinova-player-detection — inference demo
Draws bounding boxes on images, video, or a folder of images.

Usage:
    python detect.py --source image.jpg
    python detect.py --source video.mp4
    python detect.py --source screenshots/
    python detect.py --source image.jpg --weights weights/yolov8s.pt --conf 0.5
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def run(source: str, weights: str, conf: float, save: bool):
    model = YOLO(weights)

    results = model.predict(
        source=source,
        conf=conf,
        save=save,
        line_width=2,
        show_labels=True,
        show_conf=True,
    )

    # Summary
    for r in results:
        n = len(r.boxes)
        src = Path(r.path).name if hasattr(r, "path") else "frame"
        print(f"{src}: {n} player{'s' if n != 1 else ''} detected")

    if save:
        print(f"\nResults saved to: runs/detect/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strinova player detection inference")
    parser.add_argument("--source", required=True, help="Image, video, or folder path")
    parser.add_argument("--weights", default="weights/yolov8n.pt", help="Model weights path")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--no-save", action="store_true", help="Don't save results to disk")
    args = parser.parse_args()

    run(
        source=args.source,
        weights=args.weights,
        conf=args.conf,
        save=not args.no_save,
    )
