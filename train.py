"""
Training script used to produce the released weights.
Requires the Roboflow dataset — see README for dataset link.
"""

from ultralytics import YOLO


def train(variant: str = "n"):
    """
    variant: "n" for nano, "s" for small
    """
    assert variant in ("n", "s"), "variant must be 'n' or 's'"

    model = YOLO(f"yolov8{variant}.pt")

    results = model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=1280,
        batch=16,
        name=f"strinova_yolov8{variant}",
        patience=10,
    )

    print(f"\nTraining complete.")
    print(f"Weights saved to: runs/detect/strinova_yolov8{variant}/weights/best.pt")
    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="n", choices=["n", "s"])
    args = parser.parse_args()
    train(args.variant)
