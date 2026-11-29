import os
import gc
import copy
from pathlib import Path

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from config import CLASSES, EPOCHS, OUTPUT_DIR


def _is_finite(tensor):
    return bool(torch.isfinite(tensor).all().item())


def _gradients_are_finite(model, device):
    finite = torch.ones((), dtype=torch.bool, device=device)
    for parameter in model.parameters():
        if parameter.grad is not None:
            finite = finite & torch.isfinite(parameter.grad).all()
    return bool(finite.item())


def _atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)



def calibrate_torchvision_batch_size(
    model,
    dataset,
    device,
    use_amp=False,
    candidates=(8, 6, 4, 2, 1),
    memory_fraction=0.88,
):
    """Select the largest batch that survives representative forward/backward steps."""
    from torch.utils.data import DataLoader, Subset
    from dataset import collate_fn

    if device.type != "cuda":
        return 1
    if not 0 < memory_fraction < 1:
        raise ValueError("memory_fraction must be between 0 and 1")

    torch.cuda.empty_cache()
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    free_bytes, _ = torch.cuda.mem_get_info(device)
    baseline_allocated = torch.cuda.memory_allocated(device)
    # Budget only a fraction of currently free memory, not total device capacity.
    memory_budget = baseline_allocated + int(free_bytes * memory_fraction)

    # Probe two deterministic, representative batches: one with many objects
    # and one spread through the dataset. Object count can affect detector loss memory.
    object_counts = [
        len(dataset.items[i]["boxes"]) for i in range(len(dataset))
    ]
    dense_indices = sorted(
        range(len(dataset)), key=lambda i: object_counts[i], reverse=True
    )
    representative = dense_indices[: max(candidates)]
    if len(representative) < len(dataset):
        stride = max(1, len(dataset) // max(candidates))
        representative += list(range(0, len(dataset), stride))[: max(candidates)]
    representative = list(dict.fromkeys(representative))

    for batch_size in candidates:
        if batch_size > len(dataset):
            continue
        probe = optimizer = scaler = loader = iterator = None
        images = targets = losses = loss = None
        selected_peak = 0
        try:
            torch.cuda.empty_cache()
            probe = copy.deepcopy(model).to(device).train()
            optimizer = torch.optim.SGD(
                [p for p in probe.parameters() if p.requires_grad],
                lr=0.001,
                momentum=0.9,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            loader = DataLoader(
                Subset(dataset, representative),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )
            iterator = iter(loader)
            torch.cuda.reset_peak_memory_stats(device)

            for images, targets in iterator:
                images = [x.to(device, non_blocking=True) for x in images]
                targets = [
                    {k: v.to(device, non_blocking=True) for k, v in y.items()}
                    for y in targets
                ]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=use_amp
                ):
                    losses = probe(images, targets)
                    loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite calibration loss")

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if not _gradients_are_finite(probe, device):
                    raise FloatingPointError("Non-finite calibration gradients")
                torch.nn.utils.clip_grad_norm_(
                    probe.parameters(), 10.0, error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()

                selected_peak = max(
                    selected_peak, torch.cuda.max_memory_allocated(device)
                )
                del images, targets, losses, loss
                images = targets = losses = loss = None

            print(
                f"Calibration batch={batch_size}: "
                f"peak={selected_peak / 1024**3:.2f} GB "
                f"(budget={memory_budget / 1024**3:.2f} GB)"
            )
            if selected_peak <= memory_budget:
                print(f"Selected micro-batch: {batch_size}")
                return batch_size
        except torch.cuda.OutOfMemoryError:
            print(f"Calibration batch={batch_size}: CUDA OOM; trying smaller batch")
        finally:
            del probe, optimizer, scaler, loader, iterator
            del images, targets, losses, loss
            gc.collect()
            torch.cuda.empty_cache()

    raise RuntimeError(
        "No candidate batch size fit the available GPU memory. "
        "Try reducing IMAGE_SIZE or freeing GPU memory."
    )


def evaluate_torchvision(model, loader, device):
    model.eval()
    model.score_thresh = 0.001
    model.detections_per_img = 100
    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=True,
    )

    with torch.inference_mode():
        for images, targets in loader:
            images = [image.to(device, non_blocking=True) for image in images]
            predictions = model(images)
            metric.update(
                [
                    {key: value.detach().cpu() for key, value in pred.items()}
                    for pred in predictions
                ],
                [
                    {key: value.detach().cpu() for key, value in target.items()}
                    for target in targets
                ],
            )

    result = metric.compute()
    output = {
        "map50_95": float(result["map"].item()),
        "map50": float(result["map_50"].item()),
    }
    if not all(torch.isfinite(torch.tensor(value)) for value in output.values()):
        raise FloatingPointError("Validation produced non-finite mAP values.")

    if "map_per_class" in result and "classes" in result:
        per_class = {}
        for class_id, class_map in zip(
            result["classes"].tolist(), result["map_per_class"].tolist()
        ):
            class_id = int(class_id)
            if 0 <= class_id < len(CLASSES):
                per_class[CLASSES[class_id]] = float(class_map)
        output["per_class_map"] = per_class

    return output


def train_torchvision(
    name,
    model,
    train_loader,
    val_loader,
    device,
    use_amp=True,
    learning_rate=0.001,
    resume=False,
):
    output = OUTPUT_DIR / name
    output.mkdir(parents=True, exist_ok=True)
    best_checkpoint = output / "best.pth"
    last_checkpoint = output / "last_training_state.pth"
    model = model.to(device)

    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=5, gamma=0.1
    )

    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_map = -1.0
    start_epoch = 1

    if resume and last_checkpoint.is_file():
        state = torch.load(last_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        best_map = float(state["best_map"])
        start_epoch = int(state["epoch"]) + 1
        print(f"{name}: resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        successful_steps = 0
        skipped_amp_steps = 0
        consecutive_skips = 0

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = [
                image.to(device, non_blocking=True) for image in images
            ]
            targets = [
                {key: value.to(device, non_blocking=True) for key, value in target.items()}
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            if not _is_finite(loss):
                components = {
                    key: float(value.detach().float().cpu())
                    for key, value in loss_dict.items()
                }
                raise FloatingPointError(
                    f"{name}: non-finite loss at epoch {epoch}, "
                    f"batch {batch_idx}: {components}"
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            gradients_finite = _gradients_are_finite(model, device)

            if not gradients_finite:
                if not amp_enabled:
                    raise FloatingPointError(
                        f"{name}: non-finite gradients in FP32 at "
                        f"epoch {epoch}, batch {batch_idx}"
                    )
                # GradScaler has recorded the overflow during unscale_; step()
                # skips this update and update() lowers the scale.
                scaler.step(optimizer)
                scaler.update()
                skipped_amp_steps += 1
                consecutive_skips += 1
                if consecutive_skips >= 10:
                    raise FloatingPointError(
                        f"{name}: 10 consecutive AMP steps skipped. "
                        "Inspect learning rate/model inputs or use FP32."
                    )
                continue

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=10.0, error_if_nonfinite=True
            )
            scaler.step(optimizer)
            scaler.update()
            consecutive_skips = 0

            running_loss += float(loss.detach().float().item())
            successful_steps += 1

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"{name} | epoch={epoch} batch={batch_idx + 1}/"
                    f"{len(train_loader)} loss={loss.item():.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.6g}"
                )

        if successful_steps == 0:
            raise RuntimeError(
                f"{name}: no optimizer updates completed in epoch {epoch}."
            )

        # Check parameters once per epoch instead of synchronizing every tensor
        # after every minibatch.
        bad_parameters = [
            parameter_name
            for parameter_name, parameter in model.named_parameters()
            if not _is_finite(parameter)
        ]
        if bad_parameters:
            raise FloatingPointError(
                f"{name}: non-finite model parameters after epoch {epoch}: "
                f"{bad_parameters[:10]}"
            )

        scheduler.step()
        validation = evaluate_torchvision(model, val_loader, device)
        average_loss = running_loss / successful_steps
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"{name} | Epoch {epoch}/{EPOCHS} | "
            f"train_loss={average_loss:.4f} | "
            f"val_mAP50-95={validation['map50_95']:.4f} | "
            f"val_mAP50={validation['map50']:.4f} | "
            f"lr={current_lr:.6g} | "
            f"AMP={'on' if amp_enabled else 'off'} | "
            f"skipped_amp_steps={skipped_amp_steps}"
        )
        if validation.get("per_class_map"):
            print(f"{name} per-class mAP50-95: {validation['per_class_map']}")

        if validation["map50_95"] > best_map:
            best_map = validation["map50_95"]
            _atomic_torch_save(model.state_dict(), best_checkpoint)

        _atomic_torch_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "best_map": best_map,
                "amp_enabled": amp_enabled,
            },
            last_checkpoint,
        )

    if not best_checkpoint.is_file():
        raise RuntimeError(f"No best checkpoint was saved for {name}")
    return best_checkpoint
