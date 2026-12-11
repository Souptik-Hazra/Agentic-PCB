import cv2
import numpy as np

from backend.agents.base_agent import BaseAgent


class HoleEdgeIntegrityAgent(BaseAgent):
    TARGET_CLASSES = {"Missing_hole", "Mouse_bite"}
    AGENT_NAME = "Hole & Edge Integrity Agent"
    VERIFICATION = (
        "CANDIDATE (Contour shape measured; hole/pad identity or board-edge "
        "deviation requires design-reference comparison)"
    )

    def _analyse_region(self, image, bbox, visualization_canvas=None):
        crop = self.extract_crop(image, bbox, padding=12)
        if crop is None:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        if visualization_canvas is not None:
            self.overlay_processed_roi(
                visualization_canvas, bbox, binary, padding=12, contours=contours
            )

        shapes = []
        for index, contour in enumerate(contours):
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
                "has_parent": bool(
                    hierarchy is not None and hierarchy[0][index][3] >= 0
                ),
            })

        return {"contour_count": len(shapes), "contours": shapes}

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates)
        preview = image.copy()
        if not filtered:
            height, width = image.shape[:2]
            self._analyse_region(image, (0, 0, width, height), preview)

        evidence, crops, measured = self.analyse_candidates(
            image, filtered, self._analyse_region, self.VERIFICATION,
            opencv_image=preview,

            region_contexts=region_contexts,

        )
        analysis = (
            "No Missing_hole or Mouse_bite candidates were routed to this specialist."
            if not filtered else
            f"Contour profiling measured {measured} of {len(filtered)} candidate(s). "
            "Image contours alone do not verify a missing drill aperture or board-edge damage."
        )
        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=preview,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
