import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from config import EPOCHS, OUTPUT_DIR


def _all_finite(tensor):
    return bool(torch.isfinite(tensor).all().item())


def evaluate_torchvision(model, loader, device):
    model.eval()
    model.score_thresh = 0.001
    model.detections_per_img = 100
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    with torch.inference_mode():
        for images, targets in loader:
            images = [image.to(device) for image in images]
            predictions = model(images)
            metric.update(
                [{key: value.detach().cpu() for key, value in pred.items()} for pred in predictions],
                [{key: value.detach().cpu() for key, value in target.items()} for target in targets],
            )

    result = metric.compute()
    map50_95 = float(result["map"].item())
    map50 = float(result["map_50"].item())
    if not (torch.isfinite(torch.tensor(map50_95)) and torch.isfinite(torch.tensor(map50))):
        raise FloatingPointError("Validation produced non-finite mAP values.")
    return {"map50_95": map50_95, "map50": map50}


def train_torchvision(name, model, train_loader, val_loader, device, use_amp=True):
    output = OUTPUT_DIR / name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pth"
    model = model.to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_map = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                losses = model(images, targets)
                loss = sum(losses.values())

            if not _all_finite(loss):
                components = {
                    key: float(value.detach().float().cpu())
                    for key, value in losses.items()
                }
                raise FloatingPointError(
                    f"{name}: non-finite loss at epoch {epoch}, "
                    f"batch {batch_idx}: {components}"
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            bad_gradients = [
                parameter_name
                for parameter_name, parameter in model.named_parameters()
                if parameter.grad is not None and not _all_finite(parameter.grad)
            ]
            if bad_gradients:
                raise FloatingPointError(
                    f"{name}: non-finite gradients at epoch {epoch}, "
                    f"batch {batch_idx}: {bad_gradients[:10]}"
                )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=10.0, error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()

            bad_parameters = [
                parameter_name
                for parameter_name, parameter in model.named_parameters()
                if not _all_finite(parameter)
            ]
            if bad_parameters:
                raise FloatingPointError(
                    f"{name}: non-finite parameters after optimizer step at "
                    f"epoch {epoch}, batch {batch_idx}: {bad_parameters[:10]}"
                )

            total_loss += float(loss.detach().float().item())

        scheduler.step()
        validation = evaluate_torchvision(model, val_loader, device)
        average_loss = total_loss / max(len(train_loader), 1)
        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | train_loss={average_loss:.4f} | "
            f"val_mAP50-95={validation['map50_95']:.4f} | "
            f"val_mAP50={validation['map50']:.4f} | "
            f"AMP={'on' if amp_enabled else 'off'}"
        )

        if validation["map50_95"] > best_map:
            best_map = validation["map50_95"]
            torch.save(model.state_dict(), checkpoint)

    if not checkpoint.is_file():
        raise RuntimeError(f"No checkpoint was saved for {name}")
    return checkpoint
