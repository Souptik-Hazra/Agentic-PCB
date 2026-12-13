import numpy as np
import pytest

from backend.services.region_analysis_service import RegionAnalysisService


def test_detector_only_candidate_is_retained():
    service = RegionAnalysisService()
    result = service.analyse(
        np.zeros((100, 120, 3), dtype=np.uint8),
        [{
            "detection_id": "det_001",
            "class_id": 1,
            "class_name": "Missing_hole",
            "confidence": 0.91,
            "bbox": [20, 25, 40, 45],
        }],
    )

    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["verification_state"] == "detector_only_candidate"
    assert result["region_contexts"][0]["region_id"] == "det_001"
    assert result["region_contexts"][0]["context_crop"].size > 0


def test_overlapping_pathway_candidates_are_associated_not_score_fused():
    service = RegionAnalysisService(match_iou_threshold=0.3)
    candidates = service.build_candidates(
        [{
            "detection_id": "det_001",
            "class_id": 1,
            "class_name": "Short",
            "confidence": 0.88,
            "bbox": [10, 10, 40, 40],
        }],
        [{
            "region_id": "anom_001",
            "anomaly_score": 0.97,
            "bbox": [12, 12, 39, 39],
        }],
    )

    result = service.apply_cgcv(candidates)

    assert len(result) == 1
    assert result[0]["verification_state"] == "spatially_associated_candidate"
    assert result[0]["source_pathways"] == ["known_detector", "anomaly_detector"]
    assert result[0]["detector_confidence"] == 0.88
    assert result[0]["anomaly_score"] == 0.97
    assert result[0]["anomaly_region_id"] == "anom_001"
    assert "combined_score" not in result[0]


def test_unmatched_anomaly_candidate_is_retained():
    service = RegionAnalysisService()
    candidates = service.build_candidates(
        [],
        [{"region_id": "anom_001", "anomaly_score": 0.9, "bbox": [70, 70, 90, 90]}],
    )

    result = service.apply_cgcv(candidates)

    assert len(result) == 1
    assert result[0]["verification_state"] == "anomaly_only_candidate"


def test_invalid_bbox_is_rejected():
    service = RegionAnalysisService()
    with pytest.raises(ValueError, match="positive width and height"):
        service.build_candidates([{
            "detection_id": "det_bad",
            "confidence": 0.5,
            "bbox": [10, 10, 10, 20],
        }])


def test_context_window_is_clipped_to_image_bounds():
    service = RegionAnalysisService(context_scale=3.0)
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    result = service.analyse(
        image,
        [{
            "detection_id": "det_edge",
            "class_id": 1,
            "class_name": "Mouse_bite",
            "confidence": 0.8,
            "bbox": [0, 0, 8, 8],
        }],
    )

    context_box = result["region_contexts"][0]["context_bbox_xyxy"]
    assert context_box[0] == 0
    assert context_box[1] == 0
    assert context_box[2] <= 60
    assert context_box[3] <= 50


@pytest.mark.parametrize("confidence", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_detector_confidence_is_rejected(confidence):
    service = RegionAnalysisService()
    with pytest.raises(ValueError, match="Invalid detector confidence"):
        service.build_candidates([{
            "detection_id": "det_invalid",
            "confidence": confidence,
            "bbox": [1, 1, 5, 5],
        }])


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1])
def test_invalid_anomaly_score_is_rejected(score):
    service = RegionAnalysisService()
    with pytest.raises(ValueError, match="Invalid anomaly score"):
        service.build_candidates([], [{
            "region_id": "anom_invalid",
            "anomaly_score": score,
            "bbox": [1, 1, 5, 5],
        }])


def test_empty_image_dimensions_are_rejected():
    service = RegionAnalysisService()
    with pytest.raises(ValueError, match="dimensions must be positive"):
        service.analyse(np.zeros((0, 10, 3), dtype=np.uint8), [])


@pytest.mark.parametrize(
    "hough_lines",
    [
        np.array([[[10, 10, 30, 30]]], dtype=np.int32),
        np.array([[10, 10, 30, 30]], dtype=np.int32),
        np.array([10, 10, 30, 30], dtype=np.int32),
    ],
)
def test_hough_line_output_shapes_are_handled(monkeypatch, hough_lines):
    service = RegionAnalysisService()
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "backend.services.region_analysis_service.cv2.HoughLinesP",
        lambda *args, **kwargs: hough_lines,
    )

    result = service.analyse(
        image,
        [{
            "detection_id": "det_line",
            "class_id": 1,
            "class_name": "Short",
            "confidence": 0.9,
            "bbox": [20, 20, 40, 40],
        }],
    )

    line_segments = result["region_contexts"][0]["image_primitives"]["line_segments"]
    assert len(line_segments) == 1
    assert line_segments[0]["start_xy"] == [10 + result["region_contexts"][0]["context_bbox_xyxy"][0],
                                               10 + result["region_contexts"][0]["context_bbox_xyxy"][1]]
    assert line_segments[0]["end_xy"] == [30 + result["region_contexts"][0]["context_bbox_xyxy"][0],
                                             30 + result["region_contexts"][0]["context_bbox_xyxy"][1]]



def test_line_relationship_uses_segment_not_its_bounding_box(monkeypatch):
    service = RegionAnalysisService(context_scale=2.0)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(
        "backend.services.region_analysis_service.cv2.findContours",
        lambda *args, **kwargs: ([], None),
    )
    monkeypatch.setattr(
        "backend.services.region_analysis_service.cv2.HoughLinesP",
        lambda *args, **kwargs: np.array([[[10, 10, 40, 40]]], dtype=np.int32),
    )
    result = service.analyse(
        image, [{"detection_id": "det_line_geom", "bbox": [10, 38, 20, 48]}]
    )
    relation = result["region_contexts"][0]["spatial_relationships"][0]
    assert relation["primitive_type"] == "line_segment"
    assert relation["intersects_candidate_bbox"] is False
    assert relation["minimum_geometry_distance_px"] > 0


def test_contour_relationship_reports_geometry_distance(monkeypatch):
    service = RegionAnalysisService(context_scale=2.0)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    contour = np.array([[[10, 10]], [[50, 10]], [[10, 50]]], dtype=np.int32)
    monkeypatch.setattr(
        "backend.services.region_analysis_service.cv2.findContours",
        lambda *args, **kwargs: ([contour], None),
    )
    monkeypatch.setattr(
        "backend.services.region_analysis_service.cv2.HoughLinesP",
        lambda *args, **kwargs: None,
    )
    result = service.analyse(
        image, [{"detection_id": "det_contour_geom", "bbox": [40, 40, 48, 48]}]
    )
    relation = result["region_contexts"][0]["spatial_relationships"][0]
    assert relation["primitive_type"] == "contour"
    assert "minimum_geometry_distance_px" in relation
    assert "minimum_bbox_distance_px" not in relation
