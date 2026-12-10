"""Train the optional PCB anomaly memory bank from normal-only images.

Example:
python -m backend.scripts.train_patchcore --normal-dir /data/pcb_normal --output backend/model_export/patchcore.pt
The supplied directory must contain defect-free images from a consistent PCB
family. Do not point this script at the six labelled defect folders.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from backend.services.patchcore_service import PatchCoreService

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--coreset-size", type=int, default=4096)
    parser.add_argument("--confirm-normal-only", action="store_true")
    args = parser.parse_args()

    if not args.confirm_normal_only:
        parser.error("Pass --confirm-normal-only after verifying every image is defect-free.")
    if not args.normal_dir.is_dir():
        parser.error(f"Normal image directory does not exist: {args.normal_dir}")
    paths = sorted(
        path for path in args.normal_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(paths) < 2:
        parser.error("Provide at least two curated, defect-free PCB images.")

    def images():
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode training image: {path}")
            yield cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    result = PatchCoreService.fit(images(), args.output, coreset_size=args.coreset_size)
    print({"normal_image_count": len(paths), **result})


if __name__ == "__main__":
    main()
