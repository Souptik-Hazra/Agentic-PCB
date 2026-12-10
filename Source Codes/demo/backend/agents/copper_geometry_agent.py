import cv2
import numpy as np
from backend.agents.base_agent import BaseAgent


class CopperGeometryAgent(BaseAgent):
    TARGET_CLASSES = {"Spur", "Spurious_copper"}
    AGENT_NAME = "Copper Geometry Agent"

    def _analyse_copper(self, image, bbox, visualization_canvas=None):
        crop = self.extract_crop(image, bbox, padding=12)
        if crop is None or crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if visualization_canvas is not None:
            self.overlay_processed_roi(
                visualization_canvas, bbox, cleaned, padding=12, contours=contours
            )

        shapes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            if area >= 3:
                _, _, w, h = cv2.boundingRect(contour)
                aspect_ratio = round(w / h if h else 0, 2)
                circularity = round(4 * np.pi * area / (perimeter ** 2) if perimeter else 0, 3)
                shapes.append({
                    "area": round(float(area), 2),
                    "perimeter": round(float(perimeter), 2),
                    "aspect_ratio": aspect_ratio,
                    "circularity": circularity,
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
            self._analyse_copper(
                image, (0, 0, width, height), visualization_canvas=opencv_image
            )

        for detection in filtered:
            roi_evidence = self._analyse_copper(
                image, detection["bbox"], visualization_canvas=opencv_image
            )
            crop = self.extract_crop(image, detection["bbox"])

            if roi_evidence is not None:
                shapes = roi_evidence.get("contours", [])
                max_area = max([s["area"] for s in shapes], default=0.0)

                if max_area < 5.0:
                    status = "LOW_RISK (Minor copper roughness < 5px)"
                elif detection["class_name"] == "Spur":
                    status = "CANDIDATE (Contour geometry requires structural/reference verification)"
                    confirmed_count += 1
                else:  # Spurious_copper
                    status = "CANDIDATE (Contour geometry alone cannot establish isolated copper)"
                    confirmed_count += 1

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
            analysis = "No copper geometry defects (Spurs or Spurious Copper) were detected."
        else:
            analysis = (
                f"OpenCV contour morphology measured {confirmed_count} of {len(filtered)} copper defects. "
                f"Active verification identifies residual copper etching artifacts and trace margin protrusions."
            )

        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=opencv_image,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
