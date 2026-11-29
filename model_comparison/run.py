import random

import cv2
import kagglehub
import numpy as np
import torch

from config import OUTPUT_DIR, SEED
from dataset import resolve_dataset, load_samples, make_loaders
from yolo_dataset import prepare_yolo_dataset
from models import build_retinanet, build_fcos
from train import train_yolo, train_torchvision
from evaluate import evaluate_yolo, evaluate_detector, save_comparison


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required. In Colab, select Runtime > Change runtime type > T4 GPU.")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    cv2.setNumThreads(0)

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

    download_path = kagglehub.dataset_download("akhatova/pcb-defects")
    base_dir = resolve_dataset(download_path)
    train, val, test = load_samples(base_dir)
    train_loader, val_loader, test_loader = make_loaders(train, val, test)
    data_yaml = prepare_yolo_dataset(train, val, test)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    yolo_checkpoint = train_yolo(data_yaml)
    retina_checkpoint = train_torchvision(
        "retinanet", build_retinanet(), train_loader, val_loader, device
    )
    fcos_checkpoint = train_torchvision(
        "fcos", build_fcos(), train_loader, val_loader, device
    )

    results = [
        evaluate_yolo(yolo_checkpoint, data_yaml),
        evaluate_detector("RetinaNet ResNet50-FPN", build_retinanet, retina_checkpoint, test_loader, device),
        evaluate_detector("FCOS ResNet50-FPN", build_fcos, fcos_checkpoint, test_loader, device),
    ]
    save_comparison(results)
    return results


if __name__ == "__main__":
    run()
