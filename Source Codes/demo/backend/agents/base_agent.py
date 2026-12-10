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

    def get_detections(self, image, detections):
        if detections is None:
            raise ValueError("Shared detector predictions are required for agent analysis.")
        return [dict(d) for d in detections if d.get("class_name") in self.TARGET_CLASSES]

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

    def build_findings(self, image, detections, evidence, analysis, crops=None, opencv_image=None):
        """Return findings including annotated image and cropped defect patches."""
        visualization_started = time.perf_counter()
        annotated_image = draw_predictions(image, detections)
        return {
            "agent_name": self.AGENT_NAME,
            "assigned_classes": sorted(self.TARGET_CLASSES),
            "filtered_detections": detections,
            "defect_counts": dict(Counter(d["class_name"] for d in detections)),
            "annotated_image": annotated_image,
            "opencv_image": opencv_image,
            "opencv_evidence": evidence,
            "analysis": analysis,
            "crops": crops or [],
            "visualization_duration_s": time.perf_counter() - visualization_started,
        }
