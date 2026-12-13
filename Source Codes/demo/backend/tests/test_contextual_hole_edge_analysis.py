import numpy as np

from backend.agents.hole_edge_integrity_agent import HoleEdgeIntegrityAgent


def test_short_candidate_receives_contextual_hole_edge_review():
    agent = HoleEdgeIntegrityAgent()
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
        contextual_classes={"Open_circuit", "Short", "Spur", "Spurious_copper"},
    )

    assert findings["filtered_detections"] == []
    assert [item["detection_id"] for item in findings["contextual_detections"]] == ["det_001"]
    assert findings["contextual_evidence"][0]["specialist_analysis_status"].startswith(
        "CONTEXTUAL ONLY"
    )
    assert "No defect class was reassigned" in findings["contextual_analysis"]
