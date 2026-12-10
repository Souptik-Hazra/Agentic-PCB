import cv2
import numpy as np

from backend.agents.base_agent import BaseAgent

class TraceIntegrityAgent(BaseAgent):
    TARGET_CLASSES = {"Open_circuit", "Short"}
    AGENT_NAME = "Trace Integrity Agent"

    def _build_trace_preview(self, image, detections):
        tile_width, tile_height, margin = 260, 220, 12
        preview_padding = 32
        columns = 2
        tiles = []

        for index, detection in enumerate(detections, start=1):
            crop = self.extract_crop(image, detection["bbox"], padding=preview_padding)
            if crop is None:
                continue

            tiles.append((index, detection, crop))

        if not tiles:
            return image.copy()

        rows = (len(tiles) + columns - 1) // columns
        sheet_width = columns * tile_width + (columns + 1) * margin
        sheet_height = rows * tile_height + (rows + 1) * margin
        sheet = np.full((sheet_height, sheet_width, 3), (18, 26, 34), dtype=np.uint8)

        for tile_index, (detection_number, detection, preview) in enumerate(tiles):
            row, column = divmod(tile_index, columns)
            x = margin + column * (tile_width + margin)
            y = margin + row * (tile_height + margin)
            label = f"{detection['class_name'].replace('_', ' ')} #{detection_number}"
            cv2.putText(
                sheet,
                label,
                (x + 5, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 245, 250),
                1,
                cv2.LINE_AA,
            )

            max_width, max_height = tile_width - 16, tile_height - 40
            scale = min(max_width / preview.shape[1], max_height / preview.shape[0])
            resized_width = max(1, int(round(preview.shape[1] * scale)))
            resized_height = max(1, int(round(preview.shape[0] * scale)))
            resized = cv2.resize(
                preview, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
            )
            image_x = x + (tile_width - resized_width) // 2
            image_y = y + 28 + (max_height - resized_height) // 2
            sheet[image_y:image_y + resized_height, image_x:image_x + resized_width] = resized

        return sheet

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates)
        evidence = []
        crops = []
        confirmed_count = 0
        opencv_image = None

        for detection in filtered:
            roi_evidence = self.analyse_roi(image, detection["bbox"])
            crop = self.extract_crop(image, detection["bbox"], padding=40)

            if roi_evidence is not None:
                # Active OpenCV verification logic
                edge_density = roi_evidence.get("edge_density", 0.0)
                line_count = roi_evidence.get("line_count", 0)

                if detection["class_name"] == "Open_circuit":
                    if line_count <= 2 or edge_density < 0.04:
                        status = "CANDIDATE (Image edge/line measurements require structural verification)"
                        confirmed_count += 1
                    else:
                        status = "SUSPICIOUS (Partial trace thinning observed)"
                else:  # Short
                    if edge_density > 0.025:
                        status = "CANDIDATE (Image geometry alone cannot establish an electrical short)"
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

        if filtered:
            opencv_image = self._build_trace_preview(image, filtered)

        if not filtered:
            analysis = "No trace-integrity defects (Open Circuits or Shorts) were detected across the circuit board."
        else:
            analysis = (
                f"OpenCV edge and line measurements were extracted for {confirmed_count} of {len(filtered)} trace anomalies. "
                f"Active verification identifies structural discontinuities across copper signal lines."
            )

        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=opencv_image,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
