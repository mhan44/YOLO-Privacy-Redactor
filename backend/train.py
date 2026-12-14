from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

#Project directories
ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "face": ROOT / "data/face/data.yaml",
    "face_wider": ROOT / "data/face_wider/data.yaml",
    "license_plate": ROOT / "data/license_plate/data.yaml",
}

def train_model(target, epochs=3, weights="yolo11n.pt"):
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    SEED = 1
    dataset = DATASETS[target]

    if not dataset.exists():
        raise FileNotFoundError(dataset)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Training:", target)

    model = YOLO(weights)

    model.train(
        data=str(dataset),
        epochs=epochs,
        imgsz=640,
        batch=4,
        patience=15,
        device=DEVICE,
        workers=0,
        seed=SEED,
        project=str(ROOT / "runs"),
        name=f"{target}_detection",
        exist_ok=True
    )

    print(f"{target} training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        choices=["face", "face_wider", "license_plate"],
        required=True
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=3
    )

    parser.add_argument(
    "--weights",
    type=str,
    default="yolo11n.pt"
    )

    args = parser.parse_args()

    train_model(args.target, args.epochs, args.weights)