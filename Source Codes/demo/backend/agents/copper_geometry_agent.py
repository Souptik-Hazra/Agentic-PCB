import cv2
import numpy as np

from backend.agents.base_agent import BaseAgent


class CopperGeometryAgent(BaseAgent):
    TARGET_CLASSES = {"Spur", "Spurious_copper"}
    AGENT_NAME = "Copper Geometry Agent"
    VERIFICATION = (
        "CANDIDATE (Contour geometry measured; copper identity and design-rule "
        "deviation require reference verification)"
    )

    def _analyse_copper(self, image, bbox, visualization_canvas=None):
        crop = self.extract_crop(image, bbox, padding=12)
        if crop is None:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        cleaned = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if visualization_canvas is not None:
            self.overlay_processed_roi(
                visualization_canvas, bbox, cleaned, padding=12, contours=contours
            )

        shapes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area < 3:
                continue
            _, _, width, height = cv2.boundingRect(contour)
            shapes.append({
                "area": round(float(area), 2),
                "perimeter": round(float(perimeter), 2),
                "aspect_ratio": round(width / height if height else 0, 2),
                "circularity": round(
                    4 * np.pi * area / perimeter**2 if perimeter else 0, 3
                ),
            })

        return {"contour_count": len(shapes), "contours": shapes}

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates)
        preview = image.copy()
        if not filtered:
            height, width = image.shape[:2]
            self._analyse_copper(image, (0, 0, width, height), preview)

        evidence, crops, measured = self.analyse_candidates(
            image, filtered, self._analyse_copper, self.VERIFICATION,
            opencv_image=preview,

            region_contexts=region_contexts,

        )
        analysis = (
            "No Spur or Spurious_copper candidates were routed to this specialist."
            if not filtered else
            f"Contour morphology measured {measured} of {len(filtered)} candidate(s). "
            "These measurements do not establish copper identity or a design-rule violation."
        )
        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=preview,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
