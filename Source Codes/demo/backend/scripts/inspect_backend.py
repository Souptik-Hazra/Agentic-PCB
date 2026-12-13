"""Run and inspect backend stages from Git Bash without the frontend or LLM report."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from dotenv import load_dotenv

DEMO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEMO_DIR))
load_dotenv(DEMO_DIR / ".env")

from backend.agents.trace_integrity_agent import TraceIntegrityAgent
from backend.agents.copper_geometry_agent import CopperGeometryAgent
from backend.agents.hole_edge_integrity_agent import HoleEdgeIntegrityAgent
from backend.agents.board_assessment_agent import BoardAssessmentAgent
from backend.services.detection_service import DetectionService
from backend.services.patchcore_service import PatchCoreService
from backend.services.region_analysis_service import RegionAnalysisService
from backend.orchestration.graph import build_inspection_graph


def simplify(value):
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): simplify(v) for k, v in value.items()
                if k not in {"annotated_image", "opencv_image", "context_crop", "base64", "crops"}}
    if isinstance(value, (list, tuple)):
        return [simplify(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def main():
    parser = argparse.ArgumentParser(description="Inspect PCB backend outputs without starting API/frontend.")
    parser.add_argument("--image", required=True, help="Path to a PCB image")
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.is_file():
        parser.error(f"Image not found: {image_path}")
    if not 0.0 < args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")

    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.uint8)
    print(f"IMAGE: {image_path}")
    print(f"SHAPE: {image.shape} | threshold={args.threshold}")

    detector = DetectionService()
    anomaly_service = None
    artifact_dir = Path(os.getenv("PCB_ANOMALY_MODEL_DIR", DEMO_DIR / "anomaly_model"))
    if artifact_dir.is_dir():
        try:
            anomaly_service = PatchCoreService(artifact_dir)
            print(f"PATCHCORE: loaded from {artifact_dir}")
        except Exception as exc:
            print(f"PATCHCORE: unavailable ({type(exc).__name__}: {exc})")
    else:
        print(f"PATCHCORE: disabled (artifact directory missing: {artifact_dir})")

    graph = build_inspection_graph(
        detector=detector,
        trace_agent=TraceIntegrityAgent(detector),
        copper_agent=CopperGeometryAgent(detector),
        hole_edge_agent=HoleEdgeIntegrityAgent(detector),
        board_agent=BoardAssessmentAgent(detector),
        region_analysis_service=RegionAnalysisService(),
        anomaly_service=anomaly_service,
        report_service=None,
    )

    try:
        for update in graph.stream(
            {"image": image, "threshold": args.threshold}, stream_mode="updates"
        ):
            for node, output in update.items():
                print(f"\\n{'=' * 18} {node.upper()} {'=' * 18}")
                print(json.dumps(simplify(output), indent=2, default=str))
    except Exception:
        print("\\nPIPELINE FAILED:", file=sys.stderr)
        raise

    print("\\nBackend inspection finished. No frontend or LLM report was started.")


if __name__ == "__main__":
    main()
