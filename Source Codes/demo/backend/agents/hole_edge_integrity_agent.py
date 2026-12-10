import cv2
import numpy as np
from backend.agents.base_agent import BaseAgent


class HoleEdgeIntegrityAgent(BaseAgent):
    TARGET_CLASSES = {"Missing_hole", "Mouse_bite"}
    AGENT_NAME = "Hole & Edge Integrity Agent"

    def _analyse_region(self, image, bbox, visualization_canvas=None):
        crop = self.extract_crop(image, bbox, padding=12)
        if crop is None or crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if visualization_canvas is not None:
            self.overlay_processed_roi(
                visualization_canvas, bbox, binary, padding=12, contours=contours
            )

        shapes = []
        for index, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area >= 3:
                _, _, w, h = cv2.boundingRect(contour)
                circularity = round(4 * np.pi * area / (perimeter ** 2) if perimeter else 0, 3)
                shapes.append({
                    "area": round(float(area), 2),
                    "perimeter": round(float(perimeter), 2),
                    "aspect_ratio": round(w / h if h else 0, 2),
                    "circularity": circularity,
                    "has_parent": bool(hierarchy is not None and hierarchy[0][index][3] >= 0),
                })

        return {"contour_count": len(shapes), "contours": shapes}

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates)
        evidence = []
        crops = []
        confirmed_count = 0
        opencv_image = image.copy()
        if not filtered:
            height, width = image.shape[:2]
            self._analyse_region(
                image, (0, 0, width, height), visualization_canvas=opencv_image
            )

        for detection in filtered:
            roi_evidence = self._analyse_region(
                image, detection["bbox"], visualization_canvas=opencv_image
            )
            crop = self.extract_crop(image, detection["bbox"])

            if roi_evidence is not None:
                shapes = roi_evidence.get("contours", [])

                if detection["class_name"] == "Missing_hole":
                    # Check if a drill hole circle is actually present
                    has_circular_hole = any(
                        s["circularity"] > 0.45 and s["area"] > 15.0 for s in shapes
                    )
                    if has_circular_hole:
                        status = "FALSE_POSITIVE (Drill aperture verified present by OpenCV)"
                    else:
                        status = "CANDIDATE (Aperture absence requires pad/hole reference verification)"
                        confirmed_count += 1
                else:  # Mouse_bite
                    has_irregular_edge = any(s["circularity"] < 0.4 and s["area"] > 8.0 for s in shapes)
                    if has_irregular_edge:
                        status = "CANDIDATE (Irregular edge geometry requires board-edge reference verification)"
                        confirmed_count += 1
                    else:
                        status = "SUSPICIOUS (Minor board edge variance)"

                detection["verification"] = status
                evidence.append({
                    "detection_id": detection["detection_id"],
                    "class_name": detection["class_name"],
                    "evidence": roi_evidence,
                    "verification": status,
                })

            if crop is not None:
                crops.append({
                    "detection_id": detection["detection_id"],
                    "class_name": detection["class_name"],
                    "base64": self.crop_to_base64(crop),
                })

        if not filtered:
            analysis = "No hole or edge integrity defects (Missing Holes or Mouse Bites) were detected."
        else:
            analysis = (
                f"OpenCV circularity and edge profiling measured {confirmed_count} of {len(filtered)} hole/edge defects. "
                f"Active verification checks drill apertures and panel breakout margins."
            )

        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=opencv_image,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
