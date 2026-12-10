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
            row = min(2, max(0, int(((y1 + y2) / 2) / height * 3))) + 1
            col = min(2, max(0, int(((x1 + x2) / 2) / width * 3))) + 1
            region_name = f"Zone_R{row}_C{col}"
            regions[region_name] += 1
            detection["verification"] = f"LOCATED ({region_name}); structural impact not established"

            crop = self.extract_crop(image, detection["bbox"])
            if crop is not None and len(crops) < 4:
                crops.append({
                    "detection_id": detection["detection_id"],
                    "class_name": detection["class_name"] or "Unclassified anomaly",
                    "base64": self.crop_to_base64(crop),
                })

        evidence = {
            "board_dimensions": f"{width}x{height} px",
            "spatial_distribution": dict(regions),
            "candidate_region_count": len(filtered),
            "candidate_density_per_kpx2": round(len(filtered) / ((width * height) / 1_000_000), 2)
            if width and height else 0.0,
            "physical_scale_available": False,
            "electrical_connectivity_verified": False,
        }

        if not filtered:
            analysis = "No candidate regions were returned by the configured detection pathways."
        else:
            dominant_zone = regions.most_common(1)[0][0] if regions else "N/A"
            analysis = (
                f"Board-level spatial summary contains {len(filtered)} candidate region(s); "
                f"the largest count is in {dominant_zone}. This is a location summary only, "
                "not a manufacturing-risk or functional-impact conclusion."
            )

        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
