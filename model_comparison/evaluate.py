import csv

import torch
from ultralytics import YOLO

from config import OUTPUT_DIR
from models import build_retinanet, build_fcos
from train import evaluate_torchvision


def evaluate_yolo(checkpoint, data_yaml):
    model = YOLO(str(checkpoint))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=800,
        batch=2,
        device=0,
        plots=False,
        verbose=False,
    )
    return {
        "model": "YOLO26n",
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
    }


def evaluate_detector(name, builder, checkpoint, test_loader, device):
    model = builder().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = evaluate_torchvision(model, test_loader, device)
    return {"model": name, **metrics}


def save_comparison(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "map50_95", "map50"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison saved: {path}")
    for row in sorted(rows, key=lambda item: item["map50_95"], reverse=True):
        print(
            f"{row['model']}: mAP50-95={row['map50_95']:.4f}, "
            f"mAP50={row['map50']:.4f}"
        )
