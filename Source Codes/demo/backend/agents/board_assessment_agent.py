from collections import Counter
from backend.agents.base_agent import BaseAgent


class BoardAssessmentAgent(BaseAgent):
    TARGET_CLASSES = {"Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"}
    AGENT_NAME = "Board Assessment Agent"

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates, include_unclassified=True)
        height, width = image.shape[:2]
        regions = Counter()
        crops = []

        for detection in filtered:
            x1, y1, x2, y2 = detection["bbox"]
            row = min(2, int(((y1 + y2) / 2) / height * 3)) + 1
            col = min(2, int(((x1 + x2) / 2) / width * 3)) + 1
            region_name = f"Zone_R{row}_C{col}"
            regions[region_name] += 1
            detection["verification"] = f"LOCATED ({region_name})"

            crop = self.extract_crop(image, detection["bbox"])
            if crop is not None and len(crops) < 4:
                crops.append({
                    "detection_id": detection["detection_id"],
                    "class_name": detection["class_name"],
                    "base64": self.crop_to_base64(crop),
                })

        evidence = {
            "board_dimensions": f"{width}x{height} px",
            "spatial_distribution": dict(regions),
            "defect_density_per_kpx2": round(len(filtered) / ((width * height) / 1_000_000), 2) if (width * height) else 0.0,
        }

        if not filtered:
            analysis = "No defects detected across any board quadrant. Full surface integrity intact."
        else:
            dominant_zone = regions.most_common(1)[0][0] if regions else "N/A"
            analysis = (
                f"Board-level spatial assessment identified {len(filtered)} findings concentrated predominantly in {dominant_zone}. "
                f"Cluster distribution indicates localized manufacturing exposure."
            )

        return self.build_findings(image, filtered, evidence, analysis, crops=crops,
                                  region_contexts=self.select_region_contexts(filtered, region_contexts))
