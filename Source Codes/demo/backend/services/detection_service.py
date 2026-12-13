import json
from pathlib import Path

import cv2
import numpy as np
import torch

from safetensors.torch import load_file
from transformers import Swinv2Backbone

from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign

class SwinV2FPNBackbone(torch.nn.Module):
    def __init__(self, swin_body):
        super().__init__()
        self.body = swin_body
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[96, 192, 384, 768],
            out_channels=256
        )
        self.out_channels = 256

    def forward(self, x):
        stages = self.body(x).feature_maps
        features = {str(i): feature for i, feature in enumerate(stages)}
        return self.fpn(features)


class DetectionService:
    def __init__(
        self,
        model_dir=None,
        confidence_threshold=0.6
    ):
        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else Path(__file__).resolve().parents[2] / "model_export"
        )
        self.confidence_threshold = confidence_threshold

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._load_metadata()
        self.model = self._load_model()

    def _load_metadata(self):

        with open(self.model_dir / "config.json") as f:
            self.config = json.load(f)

        with open(self.model_dir / "class_mapping.json") as f:
            mapping = json.load(f)

        self.id_to_class = {
            int(k): v
            for k, v in mapping["id_to_name"].items()
        }

    def _build_model(self):
        from transformers import Swinv2Config

        # Recreate the exact SwinV2-Tiny architecture used during training.
        # The trained parameters are loaded from model.safetensors below.
        swin_config = Swinv2Config(
            image_size=256,
            patch_size=4,
            num_channels=3,
            embed_dim=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=8,
            pretrained_window_sizes=[0, 0, 0, 0],
            mlp_ratio=4.0,
            qkv_bias=True,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            drop_path_rate=0.1,
            hidden_act="gelu",
            use_absolute_embeddings=False,
            initializer_range=0.02,
            layer_norm_eps=1e-5,
            encoder_stride=32,
            out_features=["stage1", "stage2", "stage3", "stage4"],
            out_indices=[1, 2, 3, 4],
        )
        swin = Swinv2Backbone(swin_config)
        backbone = SwinV2FPNBackbone(swin)

        anchor_generator = AnchorGenerator(
            sizes=tuple(
                tuple(size) for size in self.config["anchor_sizes"]
            ),
            aspect_ratios=((0.5, 1.0, 2.0),) * 4
        )

        roi_pooler = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"],
            output_size=self.config["roi_pool_size"],
            sampling_ratio=2
        )

        return FasterRCNN(
            backbone,
            num_classes=self.config["num_classes"],
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            min_size=800,
            max_size=1024,
            box_score_thresh=0.01
        )

    def _load_model(self):
        model = self._build_model().to(self.device)

        weights_path = self.model_dir / "model.safetensors"
        state_dict = load_file(str(weights_path), device=str(self.device))
        model.load_state_dict(state_dict, strict=True)

        # Cast to float16 when weights were saved that way (saves VRAM & speeds
        # up GPU inference; falls back to float32 on CPU automatically).
        if self.config.get("weight_dtype") == "float16" and self.device.type == "cuda":
            model = model.half()

        model.eval()
        return model

    def predict(self, image_rgb, threshold=None):

        if not isinstance(image_rgb, np.ndarray):
            raise TypeError("Image must be a NumPy array.")

        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with 3 channels.")

        if image_rgb.dtype != np.uint8:
            raise ValueError("Expected an RGB uint8 image.")

        original_height, original_width = image_rgb.shape[:2]

        resized = cv2.resize(
            image_rgb,
            (800, 800),
            interpolation=cv2.INTER_LINEAR
        )

        image_tensor = (
            torch.from_numpy(resized)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .to(self.device)
        )
        if self.config.get("weight_dtype") == "float16" and self.device.type == "cuda":
            image_tensor = image_tensor.half()

        with torch.inference_mode():
            prediction = self.model([image_tensor])[0]

        boxes = prediction["boxes"].cpu().numpy()
        labels = prediction["labels"].cpu().numpy()
        scores = prediction["scores"].cpu().numpy()

        detections = []
        active_threshold = self.confidence_threshold if threshold is None else threshold

        for i, confidence in enumerate(scores):

            if confidence < active_threshold:
                continue

            class_id = int(labels[i])

            if class_id not in self.id_to_class or class_id == 0:
                continue

            x1, y1, x2, y2 = boxes[i]

            # Convert coordinates to original image dimensions
            x1 *= original_width / 800
            x2 *= original_width / 800
            y1 *= original_height / 800
            y2 *= original_height / 800

            detections.append({
                "detection_id": f"det_{len(detections) + 1:03d}",
                "class_id": class_id,
                "class_name": self.id_to_class[class_id],
                "confidence": round(float(confidence), 4),
                "bbox": [
                    round(float(x1), 1),
                    round(float(y1), 1),
                    round(float(x2), 1),
                    round(float(y2), 1)
                ]
            })

        return detections
