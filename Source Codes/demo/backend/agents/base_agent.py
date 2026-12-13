"""Shared local utilities for the four specialised PCB agents."""

from collections import Counter
import time
import io
import base64
from PIL import Image

import cv2
import numpy as np

from backend.services.visualization_service import draw_predictions

CROP_JPEG_MAX_BYTES = 128 * 1024


class BaseAgent:
    """Base class for local, detector-result-driven specialist analysis."""

    TARGET_CLASSES = frozenset()
    AGENT_NAME = "PCB Inspection Agent"

    def __init__(self, detector=None):
        self.detector = detector

    def get_detections(self, image, detections, region_candidates=None, include_unclassified=False, include_classes=None):
        """Select specialist candidates from the shared CGCV region records.

        Detector-only callers remain supported for backward compatibility.
        Anomaly-only regions are retained for board-level review, but are not
        assigned a known-defect specialist without a supported class label.
        """
        if region_candidates is not None:
            selected = []
            for candidate in region_candidates:
                class_name = candidate.get("class_name")
                if class_name not in self.TARGET_CLASSES and class_name not in (include_classes or set()) and not (include_unclassified and class_name is None):
                    continue
                selected.append({
                    "detection_id": candidate.get("region_id"),
                    "region_id": candidate.get("region_id"),
                    "class_id": candidate.get("class_id"),
                    "class_name": class_name,
                    "confidence": candidate.get("detector_confidence"),
                    "bbox": candidate.get("bbox_xyxy"),
                    "source_pathways": candidate.get("source_pathways", []),
                    "verification_state": candidate.get("verification_state"),
                    "anomaly_score": candidate.get("anomaly_score"),
                })
            return selected
        if detections is None:
            raise ValueError("Shared detector predictions or CGCV region candidates are required.")
        return [dict(d) for d in detections if d.get("class_name") in self.TARGET_CLASSES]

    @staticmethod
    def select_region_contexts(detections, region_contexts=None):
        contexts = {item.get("region_id"): item for item in (region_contexts or [])}
        return [contexts[item.get("region_id", item.get("detection_id"))]
                for item in detections
                if contexts.get(item.get("region_id", item.get("detection_id"))) is not None]

    def extract_crop(self, image, bbox, padding=16):
        """Crop region of interest from the image with padding."""
        height, width = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        cx1 = max(0, x1 - padding)
        cy1 = max(0, y1 - padding)
        cx2 = min(width, x2 + padding)
        cy2 = min(height, y2 + padding)
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        return image[cy1:cy2, cx1:cx2].copy()

    def overlay_processed_roi(self, canvas, bbox, processed, padding=12, contours=None):
        """Show an OpenCV-processed ROI in context on a copy of the source image."""
        height, width = canvas.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)
        if x2 <= x1 or y2 <= y1:
            return

        processed_rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        if processed_rgb.shape[:2] != (y2 - y1, x2 - x1):
            processed_rgb = cv2.resize(processed_rgb, (x2 - x1, y2 - y1))
        if contours:
            cv2.drawContours(processed_rgb, contours, -1, (0, 229, 170), 1)

        canvas[y1:y2, x1:x2] = processed_rgb
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), (0, 229, 170), 1)

    @staticmethod
    def crop_to_base64(crop_np):
        """Encode an RGB crop numpy array into base64 JPEG string."""
        if crop_np is None or crop_np.size == 0:
            return None
        pil_img = Image.fromarray(crop_np)
        for max_edge, quality in ((2048, 85), (1536, 80), (1024, 75), (768, 70), (512, 65), (256, 55)):
            pil_img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = buf.getvalue()
            if len(encoded) <= CROP_JPEG_MAX_BYTES:
                return base64.b64encode(encoded).decode("utf-8")
        raise ValueError("Defect crop could not be encoded within the provider image-size limit.")

    def analyse_roi(self, image, bbox, padding=12):
        crop = self.extract_crop(image, bbox, padding)
        if crop is None or crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=10, maxLineGap=5)
        edge_density = round(float(np.count_nonzero(edges) / edges.size), 4)
        return {
            "edge_density": edge_density,
            "contour_count": len(contours),
            "line_count": 0 if lines is None else len(lines),
        }


    def analyse_candidates(
        self, image, detections, analyser, status, crop_padding=16,
        opencv_image=None, region_contexts=None
    ):
        """Use shared RCSIA evidence; retain local analysis only as a fallback."""
        evidence, crops = [], []
        measured_count = 0
        context_usage = {"shared_rcsia_context": 0, "local_fallback": 0}
        contexts = {
            item.get("region_id"): item
            for item in (region_contexts or [])
            if item.get("region_id")
        }

        for detection in detections:
            region_id = detection.get("region_id") or detection.get("detection_id")
            context = contexts.get(region_id)
            if context is not None:
                context_usage["shared_rcsia_context"] += 1
                roi_evidence = {
                    "source": "shared_rcsia_context",
                    "measurements": context.get("measurements", {}),
                    "image_primitives": context.get("image_primitives", {}),
                    "spatial_relationships": context.get("spatial_relationships", []),
                    "uncertainty": context.get("uncertainty", []),
                }
            else:
                context_usage["local_fallback"] += 1
                roi_evidence = analyser(
                    image, detection["bbox"], visualization_canvas=opencv_image
                )

            crop = self.extract_crop(image, detection["bbox"], padding=crop_padding)
            if roi_evidence is not None:
                evidence.append({
                    "detection_id": detection["detection_id"],
                    "region_id": region_id,
                    "class_name": detection.get("class_name"),
                    "evidence": roi_evidence,
                    "cgcv_verification_state": detection.get("verification_state"),
                    "specialist_analysis_status": status,
                })
                measured_count += 1

            if crop is not None:
                crops.append({
                    "detection_id": detection["detection_id"],
                    "class_name": detection.get("class_name"),
                    "base64": self.crop_to_base64(crop),
                })

        return evidence, crops, measured_count

    def build_findings(self, image, detections, evidence, analysis, crops=None, opencv_image=None, region_contexts=None):
        """Return findings including annotated image and cropped defect patches."""
        visualization_started = time.perf_counter()
        context_ids = {
            item.get("region_id") for item in (region_contexts or [])
            if item.get("region_id") is not None
        }
        shared_count = sum(
            (item.get("region_id") or item.get("detection_id")) in context_ids
            for item in detections
        )
        context_usage = {
            "shared_rcsia_context": shared_count,
            "local_fallback": len(detections) - shared_count,
        }
        annotated_image = draw_predictions(
            image,
            [d for d in detections if d.get("class_id") is not None
             and d.get("class_name") is not None and d.get("confidence") is not None],
        )
        return {
            "agent_name": self.AGENT_NAME,
            "assigned_classes": sorted(self.TARGET_CLASSES),
            "filtered_detections": detections,
            "defect_counts": dict(Counter(d["class_name"] for d in detections if d.get("class_name"))),
            "annotated_image": annotated_image,
            "opencv_image": opencv_image,
            "opencv_evidence": evidence,
            "region_context_usage": context_usage,
            "region_contexts": region_contexts or [],
            "analysis": analysis,
            "crops": crops or [],
            "visualization_duration_s": time.perf_counter() - visualization_started,
        }
