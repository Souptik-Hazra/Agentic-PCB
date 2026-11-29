from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (
    retinanet_resnet50_fpn_v2,
    fcos_resnet50_fpn,
)

from config import CLASS_TO_ID


def build_retinanet(pretrained_backbone=True):
    return retinanet_resnet50_fpn_v2(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT if pretrained_backbone else None,
        num_classes=len(CLASS_TO_ID) + 1,
        detections_per_img=100,
    )


def build_fcos(pretrained_backbone=True):
    return fcos_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT if pretrained_backbone else None,
        num_classes=len(CLASS_TO_ID) + 1,
        detections_per_img=100,
    )
