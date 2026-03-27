# strinova-player-detection

> YOLOv8 real-time player detection trained on Strinova gameplay. Two model variants with TensorRT engine exports for maximum inference speed.

<p align="center">
  <img src="assets/val_batch0_pred.webp" width="90%" />
  <img src="assets/val_batch1_pred.webp" width="45%" />
  <img src="assets/val_batch2_pred.webp" width="45%" />
</p>
---

## Overview

Object detection model trained to identify enemy players in [Strinova](https://www.strinova.com/en-US), a third-person tactical shooter by iDreamSky. The model detects players in real time across varied maps, ranges, and character states — including the game's unique 2D "paper flatten" mechanic.

**Computer vision notes:**
Strinova renders a distinct red outline on enemy players. This is an interesting case study in how game visual design affects detection — the model converges unusually fast and cleanly compared to games without player highlights. Multi-target detection works reliably even through partial occlusion and at long range.

---

## Educational use

Published for computer vision research and portfolio purposes.

---

## Models & Weights

| Variant | File | Size | mAP@0.5 | Precision | Recall | Inference |
|---------|------|------|---------|-----------|--------|-----------|
| YOLOv8n (nano) | `yolov8n.pt` | 6MB | 97.7% | 96.6% | 92.3% | ~5ms |
| YOLOv8s (small) | `yolov8s.pt` | 22MB | 95.2% | 92.5% | 92.3% | ~10ms |
| YOLOv8s TensorRT | `yolov8s.engine` | 25MB | — | — | — | ~2ms |
| YOLOv8s TensorRT FP32 | `yolov8s_fp32.engine` | 61MB | — | — | — | ~3ms |

All weights on HuggingFace: [MUSTAR/strinova-player-detection](https://huggingface.co/MUSTAR/strinova-player-detection)

Trained on RTX 4070 Ti.

> **Note:** TensorRT `.engine` files are device-specific. Included engines were compiled on an RTX 4070 Ti — re-export for your GPU if needed. See [Export](#export) below.

---

## Dataset

**Source:** [Roboflow Universe — Strinova dataset](https://roboflow.com)

- 643 images, 1080p resolution
- Single class: `Players`
- Pre-annotated bounding boxes
- Standard train / val / test split

---

## Installation

```bash
git clone https://github.com/MUSTAR/strinova-player-detection
cd strinova-player-detection
pip install ultralytics
```

For TensorRT inference:
```bash
pip install tensorrt
```

---

## Inference

**Image:**
```bash
python detect.py --source image.jpg
```

**Video:**
```bash
python detect.py --source gameplay.mp4
```

**Folder:**
```bash
python detect.py --source screenshots/
```

**With TensorRT engine (fastest):**
```bash
python detect.py --source image.jpg --weights weights/yolov8s.engine
```

**Options:**
```
--weights    Path to .pt or .engine file (default: weights/yolov8n.pt)
--conf       Confidence threshold (default: 0.4)
--no-save    Don't write results to disk
```

Results save to `runs/detect/`.

---

## Export

Re-export TensorRT engine for your GPU:

```python
from ultralytics import YOLO

model = YOLO("weights/yolov8s.pt")

# Default
model.export(format="engine", device=0)

# FP32
model.export(format="engine", device=0, half=False)
```

---

## Training

```python
from ultralytics import YOLO

# Nano
model = YOLO("yolov8n.pt")
model.train(data="dataset/data.yaml", epochs=50, imgsz=1280, batch=16)

# Small
model = YOLO("yolov8s.pt")
model.train(data="dataset/data.yaml", epochs=50, imgsz=1280, batch=16)
```

---

## Repo structure

```
strinova-player-detection/
├── detect.py
├── train.py
├── assets/
│   ├── predict_scope.jpg
│   └── predict_corridor.jpg
└── weights/
    ├── yolov8n.pt              (6MB)
    ├── yolov8s.pt              (22MB)
    ├── yolov8s.engine          (25MB, RTX 4070 Ti)
    └── yolov8s_fp32.engine     (61MB, RTX 4070 Ti)
```


---

## Credits

- Dataset: Roboflow Universe community contributors
- Architecture: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Game: Strinova by iDreamSky
