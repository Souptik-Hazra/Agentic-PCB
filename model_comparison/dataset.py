import os
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from config import CLASSES, CLASS_TO_ID, IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS, SEED


def resolve_dataset(download_path):
    candidates = [os.path.join(download_path, "PCB_DATASET"), download_path]
    for candidate in candidates:
        if os.path.isdir(os.path.join(candidate, "Annotations")):
            return candidate
    for root, dirs, _ in os.walk(download_path):
        if "Annotations" in dirs:
            return root
    raise FileNotFoundError(f"Could not find Annotations under: {download_path}")


def load_samples(base_dir):
    samples = []
    for category in CLASSES:
        annotation_dir = os.path.join(base_dir, "Annotations", category)
        image_dir = os.path.join(base_dir, "images", category)
        if not os.path.isdir(annotation_dir):
            raise FileNotFoundError(f"Missing annotation directory: {annotation_dir}")

        for filename in sorted(os.listdir(annotation_dir)):
            if not filename.lower().endswith(".xml"):
                continue
            stem = os.path.splitext(filename)[0]
            image_path = os.path.join(image_dir, stem + ".jpg")
            if not os.path.isfile(image_path):
                raise FileNotFoundError(f"Image missing for annotation: {image_path}")

            root = ET.parse(os.path.join(annotation_dir, filename)).getroot()
            size_node = root.find("size")
            if size_node is None:
                raise ValueError(f"Missing XML size in {filename}")
            width = int(size_node.find("width").text)
            height = int(size_node.find("height").text)
            boxes, labels = [], []

            for obj in root.findall("object"):
                raw_class = obj.find("name").text.strip().lower()
                for class_name in CLASSES:
                    if class_name.lower() == raw_class:
                        box = obj.find("bndbox")
                        boxes.append([
                            float(box.find("xmin").text),
                            float(box.find("ymin").text),
                            float(box.find("xmax").text),
                            float(box.find("ymax").text),
                        ])
                        labels.append(CLASS_TO_ID[class_name])
                        break

            samples.append({
                "stem": stem,
                "category": category,
                "prefix": stem.split("_")[0],
                "img_path": image_path,
                "boxes": boxes,
                "labels": labels,
                "width": width,
                "height": height,
            })

    if not samples:
        raise RuntimeError(f"No annotated PCB images found in {base_dir}")
    return samples


class PCBDataset(Dataset):
    def __init__(self, items, is_train=False):
        self.items = items
        self.is_train = is_train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        image = cv2.imread(item["img_path"])
        if image is None:
            raise FileNotFoundError(item["img_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        if width != item["width"] or height != item["height"]:
            raise ValueError(f"XML/image dimensions differ: {item['img_path']}")

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        boxes = np.asarray(item["boxes"], dtype=np.float32).reshape(-1, 4).copy()
        labels = np.asarray(item["labels"], dtype=np.int64).copy()

        if len(boxes):
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]] * IMAGE_SIZE / width, 0, IMAGE_SIZE)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] * IMAGE_SIZE / height, 0, IMAGE_SIZE)
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes, labels = boxes[valid], labels[valid]
            if self.is_train and random.random() > 0.5:
                image = torch.flip(image, dims=[2])
                x1 = IMAGE_SIZE - boxes[:, 2]
                x2 = IMAGE_SIZE - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x1, x2

        # Torchvision RetinaNet/FCOS use foreground class IDs 0..N-1
        # (unlike Faster R-CNN, they do not reserve label 0 for background).
        torchvision_labels = labels - 1
        if len(torchvision_labels) and (
            torchvision_labels.min() < 0 or torchvision_labels.max() >= len(CLASSES)
        ):
            raise ValueError(f"Invalid Torchvision class IDs in {item['img_path']}")

        return image, {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(torchvision_labels, dtype=torch.int64),
        }


def collate_fn(batch):
    return tuple(zip(*batch))


def make_loaders(train, val, test, batch_size=None):
    batch_size = BATCH_SIZE if batch_size is None else int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    generator = torch.Generator().manual_seed(SEED)
    loader_options = {
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": NUM_WORKERS > 0,
    }
    if NUM_WORKERS > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(
        PCBDataset(train, is_train=True), batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, generator=generator, **loader_options,
    )
    val_loader = DataLoader(
        PCBDataset(val), batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, **loader_options,
    )
    test_loader = DataLoader(
        PCBDataset(test), batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, **loader_options,
    )
    return train_loader, val_loader, test_loader
