"""PatchCore-style PCB anomaly detection using a normal-only feature memory bank."""
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class PatchCoreService:
    INPUT_SIZE = 256

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        required = {"backbone_state_dict", "memory_bank", "threshold", "input_size"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("Invalid PatchCore checkpoint structure.")
        if int(checkpoint["input_size"]) != self.INPUT_SIZE:
            raise ValueError("PatchCore checkpoint input size does not match this service.")
        bank = checkpoint["memory_bank"]
        threshold = float(checkpoint["threshold"])
        if not isinstance(bank, torch.Tensor) or bank.ndim != 2 or not bank.shape[0]:
            raise ValueError("PatchCore checkpoint contains an invalid memory bank.")
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("PatchCore checkpoint has an invalid anomaly threshold.")

        self.backbone = self._build_backbone(False)
        self.backbone.load_state_dict(checkpoint["backbone_state_dict"])
        self.backbone.to(self.device).eval()
        self.memory_bank = bank.to(self.device)
        self.threshold = threshold

    @staticmethod
    def _build_backbone(pretrained: bool):
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        return torch.nn.ModuleDict({
            "stem": torch.nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool),
            "layer1": model.layer1, "layer2": model.layer2, "layer3": model.layer3,
        })

    @classmethod
    def _tensor(cls, image: np.ndarray, device):
        image = cv2.resize(image, (cls.INPUT_SIZE, cls.INPUT_SIZE), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div(255)
        mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
        std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
        return ((tensor - mean) / std).unsqueeze(0).to(device)

    @staticmethod
    def _descriptors(backbone, tensor):
        x = backbone["layer1"](backbone["stem"](tensor))
        layer2 = backbone["layer2"](x)
        layer3 = F.interpolate(backbone["layer3"](layer2), size=layer2.shape[-2:],
                               mode="bilinear", align_corners=False)
        return F.normalize(torch.cat([layer2, layer3], dim=1), dim=1)

    @classmethod
    def _image_features(cls, image, backbone, device):
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Normal training samples must be RGB uint8 images.")
        feature_map = cls._descriptors(backbone, cls._tensor(image, device))
        return feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])

    @classmethod
    def fit(cls, normal_images: Iterable[np.ndarray], output_path: str | Path,
            coreset_size: int = 4096, seed: int = 42,
            calibration_images: Iterable[np.ndarray] | None = None):
        """Build a memory bank from normal images; optionally calibrate on separate real normals."""
        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = cls._build_backbone(True).to(device).eval()

        def sample(images):
            features = []
            with torch.inference_mode():
                for image in images:
                    descriptors = cls._image_features(image, backbone, device)
                    indices = torch.randperm(descriptors.shape[0], device=device)[:256]
                    features.append(descriptors[indices].cpu())
            return features

        bank_images = sample(normal_images)
        if not bank_images:
            raise ValueError("At least one normal training image is required.")
        if coreset_size < 1:
            raise ValueError("coreset_size must be positive.")

        if calibration_images is None:
            if len(bank_images) < 2:
                raise ValueError("At least two normal images are required for calibration.")
            order = torch.randperm(len(bank_images)).tolist()
            split = min(max(1, round(len(order) * .2)), len(order) - 1)
            calibration = torch.cat([bank_images[i] for i in order[:split]])
            bank_images = [bank_images[i] for i in order[split:]]
        else:
            calibration_features = sample(calibration_images)
            if not calibration_features:
                raise ValueError("Provide at least one real normal calibration image.")
            calibration = torch.cat(calibration_features)

        bank = torch.cat(bank_images)
        bank = bank[torch.randperm(len(bank))[:coreset_size]].to(device).contiguous()
        calibration = calibration[::max(1, len(calibration) // 5000)].to(device)
        distances = torch.cdist(calibration, bank).min(dim=1).values
        threshold = float(torch.quantile(distances, .995).item())
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Normal calibration distances are degenerate.")

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "backbone_state_dict": backbone.state_dict(), "memory_bank": bank.cpu(),
            "threshold": threshold, "input_size": cls.INPUT_SIZE,
            "coreset_size": len(bank), "training_mode": "normal_only",
        }, output)
        return {"checkpoint": str(output), "memory_bank_image_count": len(bank_images),
                "calibration_image_count": len(calibration_features) if calibration_images is not None else split,
                "coreset_size": len(bank), "initial_threshold": threshold}

    def predict(self, image_rgb: np.ndarray):
        if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("PatchCore expects an RGB uint8 image with three channels.")
        height, width = image_rgb.shape[:2]
        with torch.inference_mode():
            feature_map = self._descriptors(self.backbone, self._tensor(image_rgb, self.device))
            h, w = feature_map.shape[-2:]
            descriptors = feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])
            scores = torch.cdist(descriptors, self.memory_bank).min(dim=1).values.reshape(1, 1, h, w)
            anomaly_map = F.interpolate(scores, size=(height, width), mode="bilinear",
                                        align_corners=False)[0, 0].cpu().numpy()

        mask = (anomaly_map > self.threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        for i in range(1, count):
            x, y, w_box, h_box, area = stats[i].tolist()
            if area < 16:
                continue
            values = anomaly_map[labels == i]
            candidates.append({
                "region_id": f"anom_{len(candidates) + 1:03d}",
                "bbox": [x, y, x + w_box, y + h_box],
                "anomaly_score": round(float(values.mean()), 6),
                "peak_anomaly_score": round(float(values.max()), 6),
                "pixel_area": int(area),
            })
        return {"anomaly_map": anomaly_map, "candidates": candidates,
                "threshold": self.threshold, "model": "resnet18_patch_memory_bank",
                "score_semantics": "nearest_feature_distance_not_defect_probability"}
