from pathlib import Path

CLASSES = [
    "Missing_hole",
    "Mouse_bite",
    "Open_circuit",
    "Short",
    "Spur",
    "Spurious_copper",
]
CLASS_TO_ID = {name: index + 1 for index, name in enumerate(CLASSES)}

IMAGE_SIZE = 800
BATCH_SIZE = 2
EPOCHS = 15
SEED = 42
NUM_WORKERS = 2

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
YOLO_DATA_DIR = OUTPUT_DIR / "yolo_dataset"
