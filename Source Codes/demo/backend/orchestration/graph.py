import time
from langgraph.graph import END, START, StateGraph
from backend.orchestration.state import PCBInspectionState


def build_inspection_graph(detector, trace_agent, copper_agent, hole_edge_agent, board_agent, supervisor=None):
    def detect(state: PCBInspectionState):
        started = time.perf_counter()
        detections = detector.predict(state["image"], threshold=state.get("threshold"))
        duration = time.perf_counter() - started
        print(f"[performance] detector_inference={duration:.3f}s")
        return {"detections": detections, "performance": {"detector_inference_s": duration}}

    def trace_analysis(state: PCBInspectionState):
        started = time.perf_counter()
        findings = trace_agent.inspect(state["image"], state["detections"])
        total = time.perf_counter() - started
        vis = findings.get("visualization_duration_s", 0.0)
        analysis = max(0.0, total - vis)
        print(f"[performance] trace_integrity_analysis={analysis:.3f}s visualization={vis:.3f}s")
        return {
            "trace_findings": findings,
            "performance": {"trace_integrity_analysis_s": analysis, "trace_integrity_visualization_s": vis},
        }

    def copper_analysis(state: PCBInspectionState):
        started = time.perf_counter()
        findings = copper_agent.inspect(state["image"], state["detections"])
        total = time.perf_counter() - started
        vis = findings.get("visualization_duration_s", 0.0)
        analysis = max(0.0, total - vis)
        print(f"[performance] copper_geometry_analysis={analysis:.3f}s visualization={vis:.3f}s")
        return {
            "copper_findings": findings,
            "performance": {"copper_geometry_analysis_s": analysis, "copper_geometry_visualization_s": vis},
        }

    def hole_edge_analysis(state: PCBInspectionState):
        started = time.perf_counter()
        findings = hole_edge_agent.inspect(state["image"], state["detections"])
        total = time.perf_counter() - started
        vis = findings.get("visualization_duration_s", 0.0)
        analysis = max(0.0, total - vis)
        print(f"[performance] hole_edge_integrity_analysis={analysis:.3f}s visualization={vis:.3f}s")
        return {
            "hole_edge_findings": findings,
            "performance": {"hole_edge_integrity_analysis_s": analysis, "hole_edge_integrity_visualization_s": vis},
        }

    def board_analysis(state: PCBInspectionState):
        started = time.perf_counter()
        findings = board_agent.inspect(state["image"], state["detections"])
        total = time.perf_counter() - started
        vis = findings.get("visualization_duration_s", 0.0)
        analysis = max(0.0, total - vis)
        print(f"[performance] board_assessment_analysis={analysis:.3f}s visualization={vis:.3f}s")
        return {
            "board_findings": findings,
            "performance": {"board_assessment_analysis_s": analysis, "board_assessment_visualization_s": vis},
        }

    def aggregate_specialists(state: PCBInspectionState):
        agent_findings = {
            "trace_integrity": state.get("trace_findings"),
            "copper_geometry": state.get("copper_findings"),
            "hole_edge_integrity": state.get("hole_edge_findings"),
            "board_assessment": state.get("board_findings"),
        }
        detections = state.get("detections", [])
        verifications_by_id = {}
        for name in ("trace_integrity", "copper_geometry", "hole_edge_integrity", "board_assessment"):
            for d in (agent_findings.get(name) or {}).get("filtered_detections", []):
                det_id = d.get("detection_id")
                if det_id and d.get("verification") and det_id not in verifications_by_id:
                    verifications_by_id[det_id] = d["verification"]
        for d in detections:
            if d.get("detection_id") in verifications_by_id:
                d["verification"] = verifications_by_id[d["detection_id"]]
        return {"agent_findings": agent_findings, "detections": detections}

    def supervisor_analysis(state: PCBInspectionState):
        agent_findings = state["agent_findings"]
        started = time.perf_counter()
        report = supervisor.reason(
            agent_findings,
            validation_feedback=state.get("validation_feedback"),
        )
        supervisor_duration = time.perf_counter() - started
        gemini_duration = report.pop("gemini_request_duration_s", 0.0)
        prev_perf = state.get("performance", {})
        performance = {
            "supervisor_reasoning_s": prev_perf.get("supervisor_reasoning_s", 0.0) + supervisor_duration,
            "gemini_request_s": prev_perf.get("gemini_request_s", 0.0) + gemini_duration,
        }
        print(f"[performance] supervisor_reasoning={supervisor_duration:.3f}s gemini_request={gemini_duration:.3f}s")
        return {"final_report": report, "performance": performance}

    def validate_report(state: PCBInspectionState):
        final_report = state.get("final_report") or {}
        if final_report.get("report_source") != "gemini":
            return {"validation_feedback": None}

        report = final_report.get("report") or {}
        valid_by_id = {
            d.get("detection_id"): d.get("class_name")
            for d in state.get("detections", [])
            if d.get("detection_id")
        }
        attached_crop_ids = {
            c.get("detection_id")
            for c in supervisor.gather_crops(state.get("agent_findings", {}))
            if c.get("detection_id")
        }

        errors = []
        visual_validation = report.get("visual_validation")
        if isinstance(visual_validation, list):
            if not valid_by_id and visual_validation:
                errors.append("visual_validation must be empty when 0 detections exist.")
            for item in visual_validation:
                if not isinstance(item, dict):
                    continue
                det_id = item.get("id")
                det_class = item.get("class")
                if not det_id or det_id not in valid_by_id:
                    errors.append(f"Hallucinated detection id '{det_id}'. Valid IDs: {sorted(valid_by_id.keys())}.")
                    continue
                expected_class = valid_by_id[det_id]
                if det_class and str(det_class).strip().lower() != str(expected_class).strip().lower():
                    errors.append(f"Class mismatch for {det_id}: got '{det_class}', expected '{expected_class}'.")
                status_text = str(item.get("status", "")).lower()
                if det_id not in attached_crop_ids and "confirm" in status_text and "not visually" not in status_text:
                    errors.append(f"{det_id} has no attached crop and cannot be marked visually confirmed.")

        if not errors:
            return {"validation_feedback": None}

        retries = state.get("retry_count", 0)
        if retries < 1:
            feedback = " ".join(errors)
            print(f"[validation] retrying supervisor once: {feedback}")
            return {"validation_feedback": feedback, "retry_count": retries + 1}

        print(f"[validation] retry exhausted, falling back to local report: {' '.join(errors)}")
        fallback = supervisor.generate_local_fallback_report(state.get("agent_findings", {}))
        fallback["gemini_error"] = "Gemini report failed validation after retry; reverted to local OpenCV active verification."
        return {
            "validation_feedback": None,
            "final_report": {"report_source": "fallback", "report": fallback},
        }

    def route_after_validation(state: PCBInspectionState):
        if state.get("validation_feedback"):
            return "supervisor"
        return END

    workflow = StateGraph(PCBInspectionState)

    # Nodes
    workflow.add_node("detect", detect)
    workflow.add_node("trace_analysis", trace_analysis)
    workflow.add_node("copper_analysis", copper_analysis)
    workflow.add_node("hole_edge_analysis", hole_edge_analysis)
    workflow.add_node("board_analysis", board_analysis)
    workflow.add_node("aggregate_specialists", aggregate_specialists)
    if supervisor is not None:
        workflow.add_node("supervisor", supervisor_analysis)
        workflow.add_node("validate_report", validate_report)

    # Parallel Execution Pipeline
    workflow.add_edge(START, "detect")

    # Fan-out: All 4 specialist agents execute concurrently in parallel
    workflow.add_edge("detect", "trace_analysis")
    workflow.add_edge("detect", "copper_analysis")
    workflow.add_edge("detect", "hole_edge_analysis")
    workflow.add_edge("detect", "board_analysis")

    # Fan-in: Wait for all 4 parallel agents to complete
    workflow.add_edge("trace_analysis", "aggregate_specialists")
    workflow.add_edge("copper_analysis", "aggregate_specialists")
    workflow.add_edge("hole_edge_analysis", "aggregate_specialists")
    workflow.add_edge("board_analysis", "aggregate_specialists")

    if supervisor is None:
        workflow.add_edge("aggregate_specialists", END)
    else:
        workflow.add_edge("aggregate_specialists", "supervisor")
        workflow.add_edge("supervisor", "validate_report")
        workflow.add_conditional_edges(
            "validate_report",
            route_after_validation,
            {"supervisor": "supervisor", END: END},
        )

    return workflow.compile()
