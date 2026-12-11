import cv2
import numpy as np

from backend.agents.base_agent import BaseAgent


class TraceIntegrityAgent(BaseAgent):
    TARGET_CLASSES = {"Open_circuit", "Short"}
    AGENT_NAME = "Trace Integrity Agent"
    VERIFICATION = (
        "CANDIDATE (Generic edge/line measurements recorded; trace identity "
        "and electrical continuity are not verified)"
    )

    def _build_trace_preview(self, image, detections):
        tile_width, tile_height, margin, columns = 260, 220, 12, 2
        tiles = [
            (index, detection, crop)
            for index, detection in enumerate(detections, start=1)
            if (crop := self.extract_crop(image, detection["bbox"], padding=32)) is not None
        ]
        if not tiles:
            return image.copy()

        rows = (len(tiles) + columns - 1) // columns
        sheet = np.full((
            rows * tile_height + (rows + 1) * margin,
            columns * tile_width + (columns + 1) * margin, 3
        ), (18, 26, 34), dtype=np.uint8)

        for index, detection, crop in tiles:
            tile_index = index - 1
            row, column = divmod(tile_index, columns)
            x, y = margin + column * (tile_width + margin), margin + row * (tile_height + margin)
            cv2.putText(
                sheet, f"{detection['class_name'].replace('_', ' ')} #{index}",
                (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (240, 245, 250), 1, cv2.LINE_AA,
            )
            max_width, max_height = tile_width - 16, tile_height - 40
            scale = min(max_width / crop.shape[1], max_height / crop.shape[0])
            size = (
                max(1, int(round(crop.shape[1] * scale))),
                max(1, int(round(crop.shape[0] * scale))),
            )
            resized = cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
            ix, iy = x + (tile_width - size[0]) // 2, y + 28 + (max_height - size[1]) // 2
            sheet[iy:iy + size[1], ix:ix + size[0]] = resized

        return sheet

    def _measure_trace(self, image, bbox, visualization_canvas=None):
        return self.analyse_roi(image, bbox)

    def inspect(self, image, detections=None, region_candidates=None, region_contexts=None):
        filtered = self.get_detections(image, detections, region_candidates)
        evidence, crops, measured = self.analyse_candidates(
            image, filtered, self._measure_trace, self.VERIFICATION, crop_padding=40

            region_contexts=region_contexts,

        )
        preview = self._build_trace_preview(image, filtered) if filtered else None
        analysis = (
            "No Open_circuit or Short candidates were routed to this specialist."
            if not filtered else
            f"Edge and line measurements were extracted for {measured} of {len(filtered)} candidate(s). "
            "These measurements do not establish trace identity, an open circuit, or an electrical short."
        )
        return self.build_findings(
            image, filtered, evidence, analysis, crops=crops, opencv_image=preview,
            region_contexts=self.select_region_contexts(filtered, region_contexts),
        )
