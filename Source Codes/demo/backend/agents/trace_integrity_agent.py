from backend.agents.base_agent import BaseAgent


class TraceIntegrityAgent(BaseAgent):
    TARGET_CLASSES = {"Open_circuit", "Short"}
    AGENT_NAME = "Trace Integrity Agent"

    def inspect(self, image, detections=None):
        filtered = self.get_detections(image, detections)
        evidence = []
        crops = []
        confirmed_count = 0

        for detection in filtered:
            roi_evidence = self.analyse_roi(image, detection["bbox"])
            crop = self.extract_crop(image, detection["bbox"])

            if roi_evidence is not None:
                # Active OpenCV verification logic
                edge_density = roi_evidence.get("edge_density", 0.0)
                line_count = roi_evidence.get("line_count", 0)

                if detection["class_name"] == "Open_circuit":
                    if line_count <= 2 or edge_density < 0.04:
                        status = "CONFIRMED (Trace gap & discontinuity measured)"
                        confirmed_count += 1
                    else:
                        status = "SUSPICIOUS (Partial trace thinning observed)"
                else:  # Short
                    if edge_density > 0.025:
                        status = "CONFIRMED (Conductive bridging profile detected)"
                        confirmed_count += 1
                    else:
                        status = "SUSPICIOUS (Narrow bridge, requires continuity testing)"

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
            analysis = "No trace-integrity defects (Open Circuits or Shorts) were detected across the circuit board."
        else:
            analysis = (
                f"OpenCV edge and line analysis verified {confirmed_count} of {len(filtered)} trace anomalies. "
                f"Active verification identifies structural discontinuities across copper signal lines."
            )

        return self.build_findings(image, filtered, evidence, analysis, crops=crops)
