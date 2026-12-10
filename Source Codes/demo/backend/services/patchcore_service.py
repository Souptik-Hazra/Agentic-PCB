"""Lightweight PatchCore-style memory-bank anomaly localisation.

Fit this model only with curated defect-free PCB images from the same board
family. It is optional: inference is disabled unless a trained checkpoint is
configured. This module does not assign semantic defect classes.
"""
from __future__ import annotations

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
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"PatchCore checkpoint not found: {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        required = {"backbone_state_dict", "memory_bank", "threshold", "input_size"}
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("Invalid PatchCore checkpoint structure.")
        if int(checkpoint["input_size"]) != self.INPUT_SIZE:
            raise ValueError("PatchCore checkpoint input size does not match this service.")
        memory_bank = checkpoint["memory_bank"]
        if not isinstance(memory_bank, torch.Tensor) or memory_bank.ndim != 2 or memory_bank.shape[0] < 1:
            raise ValueError("PatchCore checkpoint contains an invalid memory bank.")
        threshold = float(checkpoint["threshold"])
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("PatchCore checkpoint has an invalid anomaly threshold.")
        self.backbone = self._build_backbone(pretrained=False)
        self.backbone.load_state_dict(checkpoint["backbone_state_dict"], strict=True)
        self.backbone.to(self.device).eval()
        self.memory_bank = memory_bank.to(self.device)
        self.threshold = threshold
        self.coreset_size = int(self.memory_bank.shape[0])

    @staticmethod
    def _build_backbone(pretrained: bool):
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        return torch.nn.ModuleDict({
            "stem": torch.nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool),
            "layer1": model.layer1,
            "layer2": model.layer2,
            "layer3": model.layer3,
        })

    @classmethod
    def _tensor(cls, image_rgb: np.ndarray, device: torch.device):
        resized = cv2.resize(image_rgb, (cls.INPUT_SIZE, cls.INPUT_SIZE), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return ((tensor - mean) / std).unsqueeze(0).to(device)

    @staticmethod
    def _descriptors(backbone, tensor):
        x = backbone["stem"](tensor)
        x = backbone["layer1"](x)
        layer2 = backbone["layer2"](x)
        layer3 = backbone["layer3"](layer2)
        layer3 = F.interpolate(layer3, size=layer2.shape[-2:], mode="bilinear", align_corners=False)
        features = torch.cat([layer2, layer3], dim=1)
        features = F.normalize(features, p=2, dim=1)
        return features

    @classmethod
    def fit(
        cls,
        normal_images: Iterable[np.ndarray],
        output_path: str | Path,
        coreset_size: int = 4096,
        seed: int = 42,
    ):
        """Fit a memory bank from normal images only and persist the checkpoint."""
        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = cls._build_backbone(pretrained=True).to(device).eval()
        descriptors = []
        with torch.inference_mode():
            for image in normal_images:
                if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError("Normal training samples must be RGB images.")
                tensor = cls._tensor(image, device)
                feature_map = cls._descriptors(backbone, tensor)
                image_features = feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])
                # Bound host/device memory while preserving spatial diversity.
                sample_count = min(256, image_features.shape[0])
                sample_indices = torch.randperm(image_features.shape[0], device=device)[:sample_count]
                descriptors.append(image_features[sample_indices].detach().cpu())
        if not descriptors:
            raise ValueError("No normal training images were provided.")
        all_features = torch.cat(descriptors, dim=0)
        if all_features.shape[0] < 2:
            raise ValueError("At least two normal patch descriptors are required.")
        if int(coreset_size) < 1:
            raise ValueError("coreset_size must be positive.")

        # Hold out normal descriptors for threshold estimation. Using the same
        # descriptors for the bank and threshold can produce zero distances.
        permutation = torch.randperm(all_features.shape[0])
        calibration_count = max(1, int(round(all_features.shape[0] * 0.2)))
        calibration_count = min(calibration_count, all_features.shape[0] - 1)
        calibration_features = all_features[permutation[:calibration_count]]
        bank_features = all_features[permutation[calibration_count:]]
        count = min(int(coreset_size), bank_features.shape[0])
        indices = torch.randperm(bank_features.shape[0])[:count]
        memory_bank = bank_features[indices].to(device).contiguous()

        # Initial normal-only threshold; calibrate on a separate validation set
        # before using anomaly scores operationally.
        calibration_sample = calibration_features[
            ::max(1, calibration_features.shape[0] // 5000)
        ].to(device)
        nearest = torch.cdist(calibration_sample, memory_bank).min(dim=1).values
        threshold = float(torch.quantile(nearest, 0.995).item())
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Normal calibration distances are degenerate; collect more diverse normal images.")
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "backbone_state_dict": backbone.state_dict(),
            "memory_bank": memory_bank.cpu(),
            "threshold": threshold,
            "input_size": cls.INPUT_SIZE,
            "coreset_size": count,
            "training_mode": "normal_only",
        }, output)
        return {"checkpoint": str(output), "normal_patch_count": int(all_features.shape[0]),
                "coreset_size": count, "initial_threshold": threshold}

    def predict(self, image_rgb: np.ndarray):
        if (not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3
                or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8):
            raise ValueError("PatchCore expects an RGB uint8 image with three channels.")
        original_height, original_width = image_rgb.shape[:2]
        tensor = self._tensor(image_rgb, self.device)
        with torch.inference_mode():
            feature_map = self._descriptors(self.backbone, tensor)
            height, width = feature_map.shape[-2:]
            descriptors = feature_map.permute(0, 2, 3, 1).reshape(-1, feature_map.shape[1])
            distances = torch.cdist(descriptors, self.memory_bank)
            scores = distances.min(dim=1).values.reshape(height, width)
            score_map = F.interpolate(
                scores[None, None], size=(original_height, original_width),
                mode="bilinear", align_corners=False,
            )[0, 0].cpu().numpy()
        mask = (score_map > self.threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        candidates = []
        for component in range(1, count):
            x, y, width_box, height_box, area = stats[component].tolist()
            if area < 16:
                continue
            component_scores = score_map[labels == component]
            candidates.append({
                "region_id": f"anom_{len(candidates) + 1:03d}",
                "bbox": [x, y, x + width_box, y + height_box],
                "anomaly_score": round(float(component_scores.mean()), 6),
                "peak_anomaly_score": round(float(component_scores.max()), 6),
                "pixel_area": int(area),
            })
        return {
            "anomaly_map": score_map,
            "candidates": candidates,
            "threshold": self.threshold,
            "model": "resnet18_patch_memory_bank",
            "score_semantics": "nearest_feature_distance_not_defect_probability",
        }
