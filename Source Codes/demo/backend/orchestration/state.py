from typing import Annotated, TypedDict, Any
import numpy as np

def _merge_dicts(left: dict[str, float] | None, right: dict[str, float] | None) -> dict[str, float]:
    return {**(left or {}), **(right or {})}

class PCBInspectionState(TypedDict, total=False):

    # Input
    image: np.ndarray
    threshold: float | None

    # Shared detector output
    detections: list[dict[str, Any]]
    anomaly_candidates: list[dict[str, Any]]
    anomaly_metadata: dict[str, Any]
    region_candidates: list[dict[str, Any]]
    region_contexts: list[dict[str, Any]]
    cgcv_summary: dict[str, Any]

    # Specialised agent results
    trace_findings: Any
    copper_findings: Any
    hole_edge_findings: Any
    board_findings: Any

    # Consolidated output
    agent_findings: dict[str, Any]
    final_report: Any
    report_attached_crop_ids: list[str] | None
    performance: Annotated[dict[str, float], _merge_dicts]

    # Validation status
    validation_feedback: str | None
    retry_count: int
    llm_request_count: int