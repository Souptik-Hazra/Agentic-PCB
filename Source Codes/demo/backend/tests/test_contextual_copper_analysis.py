import numpy as np

from backend.agents.copper_geometry_agent import CopperGeometryAgent


def test_short_candidate_is_reviewed_as_contextual_copper_evidence():
    agent = CopperGeometryAgent()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    candidates = [{
        "region_id": "det_001",
        "class_id": 1,
        "class_name": "Short",
        "detector_confidence": 0.95,
        "bbox_xyxy": [20, 20, 60, 60],
        "verification_state": "detector_only",
        "source_pathways": ["detector"],
    }]
    contexts = [{
        "region_id": "det_001",
        "measurements": {"area": 120.0},
        "image_primitives": {"contour_count": 2},
        "spatial_relationships": [],
        "uncertainty": [],
    }]

    findings = agent.inspect(
        image,
        detections=[],
        region_candidates=candidates,
        region_contexts=contexts,
        contextual_classes={"Open_circuit", "Short"},
    )

    assert findings["filtered_detections"] == []
    assert [item["detection_id"] for item in findings["contextual_detections"]] == ["det_001"]
    assert findings["contextual_evidence"][0]["specialist_analysis_status"].startswith(
        "CONTEXTUAL ONLY"
    )
    assert "not a new defect classification" in findings["analysis"]
