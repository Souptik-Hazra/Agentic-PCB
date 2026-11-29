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
ID_TO_CLASS = {index + 1: name for index, name in enumerate(CLASSES)}

TRAIN_BOARDS = {"01", "04", "05", "06", "07", "08"}
VAL_BOARDS = {"09", "11"}
TEST_BOARDS = {"10", "12"}

IMAGE_SIZE = 800
BATCH_SIZE = 2
EPOCHS = 15
SEED = 42
NUM_WORKERS = 2

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
YOLO_DATA_DIR = OUTPUT_DIR / "yolo_dataset"
