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

    def inspect(
        self, image, detections=None, region_candidates=None, region_contexts=None,
        contextual_classes=None,
    ):
        filtered = self.get_detections(image, detections, region_candidates)
        contextual = self.get_detections(
            image, detections, region_candidates, include_classes=contextual_classes
        ) if contextual_classes else []
        primary_ids = {item.get("detection_id") for item in filtered}
        contextual = [
            item for item in contextual
            if item.get("detection_id") not in primary_ids
        ]

        preview = image.copy()
        if not filtered and not contextual:
            height, width = image.shape[:2]
            self._analyse_copper(image, (0, 0, width, height), preview)

        evidence, crops, measured = self.analyse_candidates(
            image, filtered, self._analyse_copper, self.VERIFICATION,
            opencv_image=preview, region_contexts=region_contexts,
        )
        contextual_evidence, contextual_crops, contextual_measured = self.analyse_candidates(
            image, contextual, self._analyse_copper,
            "CONTEXTUAL ONLY (copper contours measured; this does not classify the candidate as Spur or Spurious_copper)",
            opencv_image=preview, region_contexts=region_contexts,
        )

        if filtered:
            analysis = (
                f"Copper contour morphology measured {measured} of {len(filtered)} "
                "primary Spur/Spurious_copper candidate(s). Measurements do not "
                "establish copper identity or a design-rule violation."
            )
        elif contextual:
            analysis = (
                f"No primary Spur/Spurious_copper candidates. Performed contextual "
                f"copper-geometry measurements on {contextual_measured} of "
                f"{len(contextual)} candidate(s) from {', '.join(sorted(contextual_classes))}. "
                "These are supporting geometric observations only, not a new defect classification."
            )
        else:
            analysis = "No primary or contextual candidates were routed to Copper Geometry."

        findings = self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=preview,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
        findings.update({
            "contextual_detections": contextual,
            "contextual_evidence": contextual_evidence,
            "contextual_crops": contextual_crops,
            "contextual_region_contexts": self.select_region_contexts(contextual, region_contexts),
            "contextual_analysis": (
                f"Contextual-only geometry review: {contextual_measured}/{len(contextual)} "
                "candidate regions measured. No defect class was reassigned."
                if contextual else None
            ),
        })
        return findings
