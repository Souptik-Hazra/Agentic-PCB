"""Region-level candidate association and RCSIA context evidence.

This first implementation deliberately reports image-derived geometry only.
It does not label contours as traces/pads/holes or infer electrical impact.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class RegionAnalysisService:
    """Build common candidate records, apply CGCV and extract local context."""

    def __init__(self, context_scale: float = 2.5, match_iou_threshold: float = 0.30):
        if context_scale < 1.0:
            raise ValueError("context_scale must be at least 1.0")
        if not 0.0 <= match_iou_threshold <= 1.0:
            raise ValueError("match_iou_threshold must be between 0 and 1")
        self.context_scale = float(context_scale)
        self.match_iou_threshold = float(match_iou_threshold)

    @staticmethod
    def _bbox(value: Any) -> list[float]:
        try:
            if len(value) != 4:
                raise ValueError
            box = [float(v) for v in value]
        except (TypeError, ValueError):
            raise ValueError("A candidate bbox must contain four numeric coordinates") from None
        if not np.isfinite(box).all():
            raise ValueError("Candidate bbox coordinates must be finite")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Candidate bbox must have positive width and height")
        return box

    @staticmethod
    def _iou(box_a: list[float], box_b: list[float]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0

    def build_candidates(
        self,
        detections: list[dict[str, Any]],
        anomaly_candidates: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Normalise detector and optional anomaly outputs into one schema."""
        candidates: list[dict[str, Any]] = []
        for index, detection in enumerate(detections or [], start=1):
            box = self._bbox(detection["bbox"])
            candidate_id = str(detection.get("detection_id") or f"det_{index:03d}").strip()
            if not candidate_id:
                raise ValueError("Detector candidate IDs must not be empty")
            confidence = detection.get("confidence")
            confidence = float(confidence) if confidence is not None else None
            if confidence is not None and (not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0):
                raise ValueError(f"Invalid detector confidence for {candidate_id}")
            candidates.append({
                "region_id": candidate_id,
                "source_pathways": ["known_detector"],
                "bbox_xyxy": box,
                "class_id": detection.get("class_id"),
                "class_name": detection.get("class_name"),
                "detector_confidence": confidence,
                "anomaly_score": None,
                "verification_state": "detector_candidate_pending",
                "matched_region_ids": [],
            })

        for index, anomaly in enumerate(anomaly_candidates or [], start=1):
            box = self._bbox(anomaly["bbox"])
            candidate_id = str(anomaly.get("region_id") or f"anom_{index:03d}").strip()
            if not candidate_id:
                raise ValueError("Anomaly candidate IDs must not be empty")
            anomaly_score = anomaly.get("anomaly_score")
            anomaly_score = float(anomaly_score) if anomaly_score is not None else None
            if anomaly_score is not None and (not np.isfinite(anomaly_score) or anomaly_score < 0.0):
                raise ValueError(f"Invalid anomaly score for {candidate_id}")
            candidates.append({
                "region_id": candidate_id,
                "source_pathways": ["anomaly_detector"],
                "bbox_xyxy": box,
                "class_id": None,
                "class_name": None,
                "detector_confidence": None,
                "anomaly_score": anomaly_score,
                "verification_state": "anomaly_candidate_pending",
                "matched_region_ids": [],
            })
        ids = [candidate["region_id"] for candidate in candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("Candidate region IDs must be unique across pathways")
        return candidates

    def apply_cgcv(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Spatially associate pathway outputs; this is not evidence verification.

        Matched detector/anomaly records are grouped by IoU only. Confidence
        gating and calibrated evidence verification are not implemented yet.
        Unmatched candidates remain independent.
        """
        known = [c for c in candidates if "known_detector" in c["source_pathways"]]
        anomalies = [c for c in candidates if "anomaly_detector" in c["source_pathways"]]
        matched_anomalies: set[str] = set()
        output: list[dict[str, Any]] = []

        for known_candidate in known:
            best = None
            best_iou = 0.0
            for anomaly_candidate in anomalies:
                if anomaly_candidate["region_id"] in matched_anomalies:
                    continue
                overlap = self._iou(
                    known_candidate["bbox_xyxy"], anomaly_candidate["bbox_xyxy"]
                )
                if overlap > best_iou:
                    best, best_iou = anomaly_candidate, overlap

            candidate = dict(known_candidate)
            if best is not None and best_iou >= self.match_iou_threshold:
                candidate["source_pathways"] = ["known_detector", "anomaly_detector"]
                candidate["verification_state"] = "spatially_associated_candidate"
                candidate["matched_region_ids"] = [best["region_id"]]
                candidate["association_iou"] = round(best_iou, 4)
                candidate["anomaly_score"] = best.get("anomaly_score")
                candidate["anomaly_bbox_xyxy"] = best["bbox_xyxy"]
                candidate["anomaly_region_id"] = best["region_id"]
                matched_anomalies.add(best["region_id"])
            else:
                candidate["verification_state"] = "detector_only_candidate"
            output.append(candidate)

        for anomaly_candidate in anomalies:
            if anomaly_candidate["region_id"] not in matched_anomalies:
                candidate = dict(anomaly_candidate)
                candidate["verification_state"] = "anomaly_only_candidate"
                output.append(candidate)

        return output

    def _analyse_context(self, image: np.ndarray, candidate: dict[str, Any]) -> dict[str, Any]:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = candidate["bbox_xyxy"]
        centre_x, centre_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        context_width = max(1.0, (x2 - x1) * self.context_scale)
        context_height = max(1.0, (y2 - y1) * self.context_scale)
        cx1 = max(0, int(np.floor(centre_x - context_width / 2.0)))
        cy1 = max(0, int(np.floor(centre_y - context_height / 2.0)))
        cx2 = min(width, int(np.ceil(centre_x + context_width / 2.0)))
        cy2 = min(height, int(np.ceil(centre_y + context_height / 2.0)))
        if cx2 <= cx1 or cy2 <= cy1:
            raise ValueError(f"Invalid context crop for region {candidate['region_id']}")

        context_crop = image[cy1:cy2, cx1:cx2].copy()
        gray = cv2.cvtColor(context_crop, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=20,
            minLineLength=max(10, min(context_crop.shape[:2]) // 20),
            maxLineGap=5,
        )
        contour_records = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area <= 0:
                continue
            bx, by, bw, bh = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            centroid = (
                [round(moments["m10"] / moments["m00"] + cx1, 2),
                 round(moments["m01"] / moments["m00"] + cy1, 2)]
                if moments["m00"] else None
            )
            perimeter = float(cv2.arcLength(contour, True))
            contour_records.append({
                "bbox_xyxy": [bx + cx1, by + cy1, bx + bw + cx1, by + bh + cy1],
                "area_px2": round(area, 2),
                "perimeter_px": round(perimeter, 2),
                "width_px": int(bw),
                "height_px": int(bh),
                "aspect_ratio": round(float(bw / bh), 4) if bh else None,
                "circularity": round(float(4 * np.pi * area / (perimeter ** 2)), 4)
                if perimeter > 0 else None,
                "centroid_xy": centroid,
            })

        line_records = []
        if lines is not None:
            line_array = np.asarray(lines)
            if line_array.size % 4 == 0:
                line_array = line_array.reshape(-1, 4)
            else:
                line_array = np.empty((0, 4), dtype=np.int32)
        else:
            line_array = np.empty((0, 4), dtype=np.int32)

        for coordinates in line_array:
            lx1, ly1, lx2, ly2 = map(int, coordinates)
            dx, dy = lx2 - lx1, ly2 - ly1
            line_records.append({
                "start_xy": [lx1 + cx1, ly1 + cy1],
                "end_xy": [lx2 + cx1, ly2 + cy1],
                "bbox_xyxy": [
                    min(lx1, lx2) + cx1, min(ly1, ly2) + cy1,
                    max(lx1, lx2) + cx1, max(ly1, ly2) + cy1,
                ],
                "length_px": round(float(np.hypot(dx, dy)), 2),
                "orientation_degrees": round(float(np.degrees(np.arctan2(dy, dx))), 2),
            })

        # Measure relationships against actual contour/segment geometry.
        # Primitives remain generic image features, not semantic PCB structures.
        candidate_rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

        def point_segment_distance(point, start, end):
            point = np.asarray(point, dtype=np.float64)
            start = np.asarray(start, dtype=np.float64)
            end = np.asarray(end, dtype=np.float64)
            vector = end - start
            length_sq = float(np.dot(vector, vector))
            if length_sq == 0:
                return float(np.linalg.norm(point - start))
            fraction = np.clip(np.dot(point - start, vector) / length_sq, 0.0, 1.0)
            return float(np.linalg.norm(point - (start + fraction * vector)))

        def segments_intersect(a, b, c, d):
            def orientation(p, q, r):
                return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

            def on_segment(p, q, r):
                return (
                    min(p[0], r[0]) - 1e-6 <= q[0] <= max(p[0], r[0]) + 1e-6
                    and min(p[1], r[1]) - 1e-6 <= q[1] <= max(p[1], r[1]) + 1e-6
                )

            o1, o2 = orientation(a, b, c), orientation(a, b, d)
            o3, o4 = orientation(c, d, a), orientation(c, d, b)
            if ((o1 > 0 > o2 or o2 > 0 > o1)
                    and (o3 > 0 > o4 or o4 > 0 > o3)):
                return True
            return (
                (abs(o1) <= 1e-6 and on_segment(a, c, b))
                or (abs(o2) <= 1e-6 and on_segment(a, d, b))
                or (abs(o3) <= 1e-6 and on_segment(c, a, d))
                or (abs(o4) <= 1e-6 and on_segment(c, b, d))
            )

        def point_to_polyline_distance(point, points, closed=False):
            pairs = list(zip(points[:-1], points[1:]))
            if closed:
                pairs.append((points[-1], points[0]))
            return min(point_segment_distance(point, start, end) for start, end in pairs)

        relationships = []
        for index, contour in enumerate(contours):
            points = contour.reshape(-1, 2).astype(np.float32)
            if len(points) < 2:
                continue
            points += np.array([cx1, cy1], dtype=np.float32)
            contour_edges = list(zip(points[:-1], points[1:])) + [(points[-1], points[0])]
            rect_edges = list(zip(candidate_rect, np.roll(candidate_rect, -1, axis=0)))
            edge_crossing = any(
                segments_intersect(a, b, c, d)
                for a, b in contour_edges for c, d in rect_edges
            )
            inside = any(x1 <= px <= x2 and y1 <= py <= y2 for px, py in points)
            corner_inside = any(
                cv2.pointPolygonTest(points.reshape(-1, 1, 2), tuple(map(float, corner)), False) >= 0
                for corner in candidate_rect
            )
            boundary_distance = min(
                [point_to_polyline_distance(corner, points, closed=True) for corner in candidate_rect]
                + [point_to_polyline_distance(point, candidate_rect, closed=True) for point in points]
            )
            intersects = inside or corner_inside or edge_crossing or boundary_distance <= 1e-6
            relationships.append({
                "primitive_id": f"contour_{index + 1:03d}",
                "primitive_type": "contour",
                "intersects_candidate_bbox": bool(intersects),
                "minimum_geometry_distance_px": round(0.0 if intersects else float(boundary_distance), 2),
                "area_px2": round(float(cv2.contourArea(contour)), 2),
            })

        for index, line in enumerate(line_records):
            start = np.asarray(line["start_xy"], dtype=np.float64)
            end = np.asarray(line["end_xy"], dtype=np.float64)
            clipped, _, _ = cv2.clipLine(
                (int(np.floor(x1)), int(np.floor(y1)),
                 max(1, int(np.ceil(x2 - x1))), max(1, int(np.ceil(y2 - y1)))),
                tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
            )
            distance = min(
                [point_segment_distance(corner, start, end) for corner in candidate_rect]
                + [point_segment_distance(point, edge_start, edge_end)
                   for point in (start, end)
                   for edge_start, edge_end in zip(candidate_rect, np.roll(candidate_rect, -1, axis=0))]
            )
            relationships.append({
                "primitive_id": f"line_{index + 1:03d}",
                "primitive_type": "line_segment",
                "intersects_candidate_bbox": bool(clipped),
                "minimum_geometry_distance_px": round(0.0 if clipped else float(distance), 2),
                "length_px": line["length_px"],
                "orientation_degrees": line["orientation_degrees"],
            })

        bbox_area = max(0.0, (x2 - x1) * (y2 - y1))

        return {
            "region_id": candidate["region_id"],
            "bbox_xyxy": candidate["bbox_xyxy"],
            "context_bbox_xyxy": [cx1, cy1, cx2, cy2],
            "context_crop": context_crop,
            "measurements": {
                "bbox_width_px": round(x2 - x1, 2),
                "bbox_height_px": round(y2 - y1, 2),
                "bbox_area_px2": round(bbox_area, 2),
                "context_width_px": cx2 - cx1,
                "context_height_px": cy2 - cy1,
                "edge_density": round(
                    float(np.count_nonzero(edges) / edges.size), 5
                ) if edges.size else 0.0,
                "contour_count": len(contour_records),
                "contour_areas_px2": [item["area_px2"] for item in contour_records],
                "line_segment_count": len(line_records),
            },
            "image_primitives": {
                "contours": contour_records,
                "line_segments": line_records,
            },
            "spatial_relationships": relationships,
            "coordinate_system": "original_image_pixels",
            "physical_scale_available": False,
            "structure_labels": [],
            "observations": [
                "Context crop and generic edge/contour measurements extracted.",
                "Contour and line-segment relationships are geometric image primitives, not semantic PCB structure labels.",
            ],
            "uncertainty": [
                "Image-only measurements do not establish trace identity or electrical connectivity.",
                "Physical dimensions require image calibration or design-reference data.",
            ],
            "reference_comparison": "not_performed",
            "impact_assessment": "not_established",
        }

    def analyse(
        self,
        image: np.ndarray,
        detections: list[dict[str, Any]],
        anomaly_candidates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("RCSIA expects an RGB image with three channels")
        if image.dtype != np.uint8:
            raise ValueError("RCSIA expects an RGB uint8 image")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("RCSIA image dimensions must be positive")

        candidates = self.build_candidates(detections, anomaly_candidates)
        height, width = image.shape[:2]
        for candidate in candidates:
            x1, y1, x2, y2 = candidate["bbox_xyxy"]
            clipped = [
                max(0.0, min(float(width), x1)),
                max(0.0, min(float(height), y1)),
                max(0.0, min(float(width), x2)),
                max(0.0, min(float(height), y2)),
            ]
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                raise ValueError(f"Candidate {candidate['region_id']} lies outside the image")
            candidate["bbox_xyxy"] = clipped
        candidates = self.apply_cgcv(candidates)
        contexts = [self._analyse_context(image, item) for item in candidates]
        return {
            "candidates": candidates,
            "region_contexts": contexts,
            "summary": {
                "candidate_count": len(candidates),
                "detector_candidate_count": sum(
                    "known_detector" in c["source_pathways"] for c in candidates
                ),
                "anomaly_candidate_count": sum(
                    "anomaly_detector" in c["source_pathways"] for c in candidates
                ),
                "spatially_associated_candidate_count": sum(
                    c["verification_state"] == "spatially_associated_candidate"
                    for c in candidates
                ),
                "context_analysis_count": len(contexts),
                "semantic_structure_extraction": "not_implemented",
            },
        }
