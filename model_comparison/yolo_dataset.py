import shutil
from pathlib import Path

import yaml

from config import CLASSES, YOLO_DATA_DIR


def prepare_yolo_dataset(train, val, test):
    # Rebuild these generated split folders to prevent stale images/labels
    # from previous dataset versions or interrupted notebook runs.
    for split in ("train", "val", "test"):
        split_root = YOLO_DATA_DIR / "images" / split
        if split_root.exists():
            shutil.rmtree(split_root)
        label_root = YOLO_DATA_DIR / "labels" / split
        if label_root.exists():
            shutil.rmtree(label_root)

    for split, items in (("train", train), ("val", val), ("test", test)):
        image_dir = YOLO_DATA_DIR / "images" / split
        label_dir = YOLO_DATA_DIR / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for index, item in enumerate(items):
            filename = f"{item['category']}_{item['stem']}_{index}.jpg"
            image_target = image_dir / filename
            label_target = label_dir / f"{Path(filename).stem}.txt"

            try:
                image_target.symlink_to(Path(item["img_path"]).resolve())
            except OSError:
                shutil.copy2(item["img_path"], image_target)

            lines = []
            width, height = item["width"], item["height"]
            for box, class_id in zip(item["boxes"], item["labels"]):
                x1, y1, x2, y2 = box
                xc, yc = ((x1 + x2) / 2) / width, ((y1 + y2) / 2) / height
                bw, bh = (x2 - x1) / width, (y2 - y1) / height
                if bw > 0 and bh > 0:
                    lines.append(
                        f"{int(class_id) - 1} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}"
                    )
            label_target.write_text("\n".join(lines), encoding="utf-8")

    data_yaml = YOLO_DATA_DIR / "dataset.yaml"
    config = {
        "path": str(YOLO_DATA_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for index, name in enumerate(CLASSES)},
    }
    data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return data_yaml
