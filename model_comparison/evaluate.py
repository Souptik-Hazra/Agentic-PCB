import csv
import json

import torch
from ultralytics import YOLO

from config import OUTPUT_DIR, ROOT
from train import evaluate_torchvision


SWIN_METADATA = ROOT.parent / "Source Codes" / "demo" / "model_export" / "metadata.json"


def evaluate_yolo(checkpoint, data_yaml):
    model = YOLO(str(checkpoint))
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=800,
        batch=2,
        device=0,
        max_det=100,
        plots=False,
        verbose=False,
    )
    return {
        "model": "YOLO26n",
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
    }


def evaluate_detector(name, builder, checkpoint, test_loader, device):
    model = builder(pretrained_backbone=False).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = evaluate_torchvision(model, test_loader, device)
    return {"model": name, **metrics}


def load_swin_baseline():
    if not SWIN_METADATA.is_file():
        raise FileNotFoundError(f"Existing Swin metadata not found: {SWIN_METADATA}")

    metadata = json.loads(SWIN_METADATA.read_text(encoding="utf-8"))
    return {
        "model": "SwinV2-Tiny + FPN + Faster R-CNN (existing)",
        "map50_95": float(metadata["mAP_50_95"]),
        "map50": float(metadata["mAP_50"]),
    }


def save_comparison(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [load_swin_baseline(), *rows]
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
