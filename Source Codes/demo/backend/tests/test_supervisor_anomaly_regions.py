from backend.agents.supervisor import SupervisorAgent


def test_aggregate_keeps_anomaly_only_regions_for_report_validation():
    state = {
        "detections": [{
            "detection_id": "det_001",
            "class_name": "Short",
            "confidence": 0.9,
            "bbox": [1, 2, 10, 12],
        }],
        "board_findings": {
            "filtered_detections": [{
                "detection_id": "anom_001",
                "class_name": None,
                "confidence": None,
                "bbox": [20, 20, 30, 30],
                "verification": "LOCATED (Zone_R2_C2)",
            }]
        },
    }

    result = SupervisorAgent.aggregate_specialists(state)

    ids = {item["detection_id"] for item in result["detections"]}
    assert ids == {"det_001", "anom_001"}


def test_report_validation_handles_missing_visual_validation_list():
    supervisor = SupervisorAgent()
    state = {
        "final_report": {
            "report_source": "gemini",
            "report": {
                "executive_summary": "Summary",
                "root_causes": [],
                "actionable_recommendations": [],
            },
        },
        "detections": [{
            "detection_id": "anom_001",
            "class_name": None,
            "verification": "LOCATED",
        }],
        "report_attached_crop_ids": [],
        "retry_count": 1,
        "agent_findings": {},
    }

    result = supervisor.validate_report(state)

    assert result["final_report"]["report_source"] == "fallback"
    assert result["validation_feedback"] is None


def test_report_validation_indexes_region_candidates_and_casefolds_crop_ids():
    supervisor = SupervisorAgent()
    state = {
        "final_report": {
            "report_source": "gemini",
            "report": {
                "executive_summary": "Summary",
                "visual_validation": [{
                    "id": "ANOM_001",
                    "class": "Unclassified anomaly",
                    "status": "Inconclusive",
                    "observation": "Insufficient visual evidence.",
                }],
                "root_causes": [],
                "actionable_recommendations": [],
            },
        },
        "region_candidates": [{
            "region_id": "anom_001",
            "class_name": None,
            "verification_state": "anomaly_only_candidate",
        }],
        "report_attached_crop_ids": ["anom_001"],
        "retry_count": 0,
    }

    result = supervisor.validate_report(state)

    assert result["validation_feedback"] is None
    assert result.get("final_report") is None
    assert state["final_report"]["report"]["visual_validation"][0]["id"] == "anom_001"


def test_aggregate_preserves_cgcv_and_specialist_status_separately():
    state = {
        "detections": [{
            "detection_id": "det_001",
            "class_name": "Short",
            "confidence": 0.9,
            "bbox": [1, 2, 10, 12],
        }],
        "region_candidates": [{
            "region_id": "det_001",
            "verification_state": "spatially_associated_candidate",
        }],
        "trace_findings": {
            "filtered_detections": [{"detection_id": "det_001"}],
            "opencv_evidence": [{
                "region_id": "det_001",
                "cgcv_verification_state": "spatially_associated_candidate",
                "specialist_analysis_status": "CANDIDATE (trace identity not verified)",
            }],
        },
    }

    result = SupervisorAgent.aggregate_specialists(state)
    detection = result["detections"][0]

    assert detection["cgcv_verification_state"] == "spatially_associated_candidate"
    assert detection["specialist_analysis_statuses"] == {
        "trace_integrity": "CANDIDATE (trace identity not verified)"
    }



def test_aggregate_accepts_board_summary_dictionary_as_non_region_evidence():
    state = {
        "detections": [{
            "detection_id": "det_001",
            "class_name": "Open_circuit",
            "bbox": [1, 2, 10, 12],
        }],
        "board_findings": {
            "filtered_detections": [{
                "detection_id": "det_001",
                "class_name": "Open_circuit",
            }],
            "opencv_evidence": {
                "board_dimensions": "100x80 px",
                "spatial_distribution": {"Zone_R1_C1": 1},
                "candidate_region_count": 1,
                "electrical_connectivity_verified": False,
            },
        },
    }

    result = SupervisorAgent.aggregate_specialists(state)

    assert result["detections"][0]["detection_id"] == "det_001"
    assert result["agent_findings"]["board_assessment"]["opencv_evidence"]["board_dimensions"] == "100x80 px"
    assert "specialist_analysis_statuses" not in result["detections"][0]


def test_visual_validation_downgrades_possible_false_positive_to_inconclusive():
    supervisor = SupervisorAgent()
    state = {
        "final_report": {
            "report_source": "gemini",
            "report": {
                "executive_summary": "Candidate review",
                "visual_validation": [{
                    "id": "det_001",
                    "class": "Missing_hole",
                    "status": "Possible false positive",
                    "observation": "The expected location is unclear in this crop.",
                }],
                "root_causes": [],
                "actionable_recommendations": [],
            },
        },
        "detections": [{"detection_id": "det_001", "class_name": "Missing_hole"}],
        "report_attached_crop_ids": ["det_001"],
        "retry_count": 0,
    }

    result = supervisor.validate_report(state)

    assert result["validation_feedback"] is None
    assert state["final_report"]["report"]["visual_validation"][0]["status"] == "INCONCLUSIVE"


def test_visual_validation_rejects_final_false_positive_claims():
    supervisor = SupervisorAgent()
    state = {
        "final_report": {
            "report_source": "gemini",
            "report": {
                "executive_summary": "Candidate review",
                "visual_validation": [{
                    "id": "det_001",
                    "class": "Missing_hole",
                    "status": "INCONCLUSIVE",
                    "observation": "This is a false positive; the hole is present.",
                }],
                "root_causes": [],
                "actionable_recommendations": [],
            },
        },
        "detections": [{"detection_id": "det_001", "class_name": "Missing_hole"}],
        "report_attached_crop_ids": ["det_001"],
        "retry_count": 1,
        "agent_findings": {},
    }

    result = supervisor.validate_report(state)

    assert result["final_report"]["report_source"] == "fallback"
    assert result["validation_feedback"] is None
