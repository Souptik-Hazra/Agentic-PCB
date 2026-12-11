import numpy as np
from backend.agents.base_agent import BaseAgent


class TraceAgentFixture(BaseAgent):
    TARGET_CLASSES = {"Open_circuit", "Short"}


def test_specialist_selects_known_class_from_cgcv_regions():
    agent = TraceAgentFixture()
    regions = [
        {
            "region_id": "det_001",
            "class_id": 3,
            "class_name": "Open_circuit",
            "detector_confidence": 0.91,
            "bbox_xyxy": [10, 20, 30, 40],
            "source_pathways": ["known_detector", "anomaly_detector"],
            "verification_state": "corroborated_candidate",
            "anomaly_score": 0.87,
        },
        {
            "region_id": "anom_002",
            "class_name": None,
            "bbox_xyxy": [50, 60, 80, 90],
            "source_pathways": ["anomaly_detector"],
            "verification_state": "anomaly_only_candidate",
        },
    ]

    selected = agent.get_detections(None, [], regions)

    assert len(selected) == 1
    assert selected[0]["detection_id"] == "det_001"
    assert selected[0]["bbox"] == [10, 20, 30, 40]
    assert selected[0]["verification_state"] == "corroborated_candidate"
    assert selected[0]["anomaly_score"] == 0.87


def test_specialist_receives_matching_region_context_only():
    agent = TraceAgentFixture()
    detections = [
        {"region_id": "det_001"},
        {"region_id": "det_002"},
    ]
    contexts = [
        {"region_id": "det_001", "measurements": {"edge_density": 0.12}},
        {"region_id": "anom_003", "measurements": {"edge_density": 0.4}},
    ]

    selected = agent.select_region_contexts(detections, contexts)

    assert len(selected) == 1
    assert selected[0]["region_id"] == "det_001"
    assert selected[0]["measurements"]["edge_density"] == 0.12


def test_board_agent_can_retain_unclassified_anomaly_region():
    agent = TraceAgentFixture()
    regions = [{
        "region_id": "anom_001",
        "class_name": None,
        "class_id": None,
        "detector_confidence": None,
        "bbox_xyxy": [5, 6, 20, 24],
        "source_pathways": ["anomaly_detector"],
        "verification_state": "anomaly_only_candidate",
        "anomaly_score": 0.93,
    }]

    selected = agent.get_detections(None, [], regions, include_unclassified=True)

    assert len(selected) == 1
    assert selected[0]["detection_id"] == "anom_001"
    assert selected[0]["class_name"] is None
    assert selected[0]["anomaly_score"] == 0.93


def test_unclassified_anomaly_is_excluded_from_defect_class_counts():
    agent = TraceAgentFixture()
    findings = agent.build_findings(
        np.zeros((32, 32, 3), dtype=np.uint8),
        [{
            "detection_id": "anom_001",
            "class_id": None,
            "class_name": None,
            "confidence": None,
            "bbox": [1, 1, 8, 8],
        }],
        {},
        "Anomaly candidate retained.",
    )

    assert findings["defect_counts"] == {}


def test_specialist_uses_shared_rcsia_context_without_repeating_roi_analysis():
    agent = TraceAgentFixture()
    detection = {
        "detection_id": "det_001",
        "region_id": "det_001",
        "class_name": "Open_circuit",
        "bbox": [10, 10, 30, 30],
    }
    contexts = [{
        "region_id": "det_001",
        "measurements": {"edge_density": 0.25},
        "image_primitives": {"line_segments": [{"length_px": 18.0}]},
        "spatial_relationships": [{"primitive_type": "line_segment"}],
        "uncertainty": ["Electrical connectivity is not verified."],
    }]

    def unexpected_local_analysis(*args, **kwargs):
        raise AssertionError("Local ROI analysis should not run when RCSIA context exists")

    evidence, _, measured = agent.analyse_candidates(
        np.zeros((40, 40, 3), dtype=np.uint8),
        [detection],
        unexpected_local_analysis,
        "CANDIDATE",
        region_contexts=contexts,
    )

    assert measured == 1
    assert evidence[0]["evidence"]["source"] == "shared_rcsia_context"
    assert evidence[0]["evidence"]["measurements"]["edge_density"] == 0.25
