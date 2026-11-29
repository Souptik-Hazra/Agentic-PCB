import shutil
from pathlib import Path

import yaml

from config import CLASSES, CLASS_TO_ID, YOLO_DATA_DIR


def prepare_yolo_dataset(train, val, test):
    for split, items in (("train", train), ("val", val), ("test", test)):
        image_dir = YOLO_DATA_DIR / "images" / split
        label_dir = YOLO_DATA_DIR / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for index, item in enumerate(items):
            filename = f"{item['category']}_{item['stem']}_{index}.jpg"
            image_target = image_dir / filename
            label_target = label_dir / f"{Path(filename).stem}.txt"

            if not image_target.exists():
                try:
                    image_target.symlink_to(Path(item["img_path"]).resolve())
                except OSError:
                    shutil.copy2(item["img_path"], image_target)

            lines = []
            width, height = item["width"], item["height"]
            for box, class_id in zip(item["boxes"], item["labels"]):
                x1, y1, x2, y2 = box
                x_center = ((x1 + x2) / 2) / width
                y_center = ((y1 + y2) / 2) / height
                box_width = (x2 - x1) / width
                box_height = (y2 - y1) / height
                if box_width > 0 and box_height > 0:
                    lines.append(
                        f"{int(class_id) - 1} {x_center:.8f} {y_center:.8f} "
                        f"{box_width:.8f} {box_height:.8f}"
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
