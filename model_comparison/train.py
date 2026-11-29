from pathlib import Path

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from ultralytics import YOLO

from config import EPOCHS, IMAGE_SIZE, OUTPUT_DIR


def train_yolo(data_yaml):
    output = OUTPUT_DIR / "yolo26n"
    model = YOLO("yolo26n.pt")
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=2,
        device=0,
        project=str(OUTPUT_DIR),
        name="yolo26n",
        exist_ok=True,
        workers=2,
        seed=42,
        max_det=100,
        plots=False,
    )
    best = output / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"YOLO best checkpoint not found: {best}")
    return best


def evaluate_torchvision(model, loader, device):
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    model.eval()

    with torch.inference_mode():
        for images, targets in loader:
            images = [image.to(device) for image in images]
            predictions = model(images)
            metric.update(
                [{key: value.detach().cpu() for key, value in pred.items()} for pred in predictions],
                [{key: value.detach().cpu() for key, value in target.items()} for target in targets],
            )

    result = metric.compute()
    return {
        "map50_95": float(result["map"].item()),
        "map50": float(result["map_50"].item()),
    }


def train_torchvision(name, model, train_loader, val_loader, device):
    output = OUTPUT_DIR / name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pth"
    model = model.to(device)

    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_map = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                losses = model(images, targets)
                loss = sum(losses.values())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().item())

        scheduler.step()
        validation = evaluate_torchvision(model, val_loader, device)
        average_loss = total_loss / max(len(train_loader), 1)
        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | "
            f"train_loss={average_loss:.4f} | "
            f"val_mAP50-95={validation['map50_95']:.4f} | "
            f"val_mAP50={validation['map50']:.4f}"
        )

        if validation["map50_95"] > best_map:
            best_map = validation["map50_95"]
            torch.save(model.state_dict(), checkpoint)

    if not checkpoint.is_file():
        raise RuntimeError(f"No checkpoint was saved for {name}")
    return checkpoint
