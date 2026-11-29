import json

from config import ROOT


SWIN_METADATA = ROOT.parent / "Source Codes" / "demo" / "model_export" / "metadata.json"


def load_swin_baseline():
    if not SWIN_METADATA.is_file():
        raise FileNotFoundError(f"Existing Swin metadata not found: {SWIN_METADATA}")

    metadata = json.loads(SWIN_METADATA.read_text(encoding="utf-8"))
    return {
        "model": "SwinV2-Tiny + FPN + Faster R-CNN (existing)",
        "map50_95": float(metadata["mAP_50_95"]),
        "map50": float(metadata["mAP_50"]),
    }
