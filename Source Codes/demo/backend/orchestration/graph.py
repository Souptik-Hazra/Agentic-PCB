import time
from langgraph.graph import END, START, StateGraph
from backend.agents.supervisor import SupervisorAgent
from backend.services.report_service import MAX_LLM_REQUESTS_PER_INSPECTION
from backend.orchestration.state import PCBInspectionState
from backend.services.region_analysis_service import RegionAnalysisService


def build_inspection_graph(
    detector,
    trace_agent,
    copper_agent,
    hole_edge_agent,
    board_agent,
    report_service=None,
    supervisor=None,
    region_analysis_service=None,
    anomaly_service=None,
):
    supervisor = supervisor or SupervisorAgent()
    region_analysis_service = region_analysis_service or RegionAnalysisService()

    def detect(state: PCBInspectionState):
        started = time.perf_counter()
        detections = detector.predict(state["image"], threshold=state.get("threshold"))
        duration = time.perf_counter() - started
        anomaly_candidates = []
        anomaly_metadata = {"status": "disabled_no_checkpoint"}
        anomaly_duration = 0.0
        if anomaly_service is not None:
            anomaly_started = time.perf_counter()
            try:
                anomaly_result = anomaly_service.predict(state["image"])
                anomaly_candidates = anomaly_result.get("candidates", [])
                anomaly_metadata = {
                    "status": "available",
                    "model": anomaly_result.get("model"),
                    "threshold": anomaly_result.get("threshold"),
                    "score_semantics": anomaly_result.get("score_semantics"),
                    "candidate_count": len(anomaly_candidates),
                }
            except Exception as error:
                # Preserve supervised inspection if the optional anomaly model
                # encounters a corrupt input, device issue or inference failure.
                anomaly_metadata = {
                    "status": "inference_failed",
                    "error_type": type(error).__name__,
                }
                print(f"[anomaly] inference skipped ({type(error).__name__})")
            anomaly_duration = time.perf_counter() - anomaly_started
        print(
            f"[performance] detector_inference={duration:.3f}s "
            f"anomaly_inference={anomaly_duration:.3f}s"
        )
        return {
            "detections": detections,
            "anomaly_candidates": anomaly_candidates,
            "anomaly_metadata": anomaly_metadata,
            "performance": {
                "detector_inference_s": duration,
                "anomaly_inference_s": anomaly_duration,
            },
        }

    def analyse_regions(state: PCBInspectionState):
        started = time.perf_counter()
        result = region_analysis_service.analyse(
            state["image"],
            state.get("detections", []),
            state.get("anomaly_candidates"),
        )
        duration = time.perf_counter() - started
        print(f"[performance] region_analysis={duration:.3f}s")
        return {
            "region_candidates": result["candidates"],
            "region_contexts": result["region_contexts"],
            "cgcv_summary": result["summary"],
            "performance": {"region_analysis_s": duration},
        }

    def route_specialists(state: PCBInspectionState):
        classes = {
            candidate.get("class_name")
            for candidate in state.get("region_candidates", [])
            if candidate.get("class_name")
        }
        routes = ["board_analysis"]
        if classes.intersection({"Open_circuit", "Short"}):
            routes.append("trace_analysis")
        if classes.intersection({"Spur", "Spurious_copper", "Open_circuit", "Short"}):
            # Trace candidates also receive contextual copper geometry review.
            # This adds evidence only and never changes their predicted class.
            routes.append("copper_analysis")
        if classes.intersection({
            "Missing_hole", "Mouse_bite", "Open_circuit", "Short",
            "Spur", "Spurious_copper",
        }):
            # Trace/copper candidates also receive contextual pad, aperture,
            # contour and board-edge shape measurements.
            routes.append("hole_edge_analysis")
        # Anomaly-only candidates have no defensible semantic class. They are
        # retained for board-level review rather than guessed into a specialist.
        print(f"[routing] selected_specialists={','.join(routes)}")
        return routes

    def analysis_node(agent, findings_key, metric, inspect_kwargs=None):
        def run(state: PCBInspectionState):
            started = time.perf_counter()
            findings = agent.inspect(
                state["image"],
                state.get("detections", []),
                region_candidates=state.get("region_candidates"),
                region_contexts=state.get("region_contexts"),
                **(inspect_kwargs or {}),
            )
            total = time.perf_counter() - started
            visualization = findings.get("visualization_duration_s", 0.0)
            analysis = max(0.0, total - visualization)
            print(
                f"[performance] {metric}_analysis={analysis:.3f}s "
                f"visualization={visualization:.3f}s"
            )
            return {
                findings_key: findings,
                "performance": {
                    f"{metric}_analysis_s": analysis,
                    f"{metric}_visualization_s": visualization,
                },
            }
        return run

    def aggregate_specialists(state: PCBInspectionState):
        return supervisor.aggregate_specialists(state)

    def report_generation(state: PCBInspectionState):
        agent_findings = state["agent_findings"]
        started = time.perf_counter()
        requests_used = state.get("llm_request_count", 0)
        request_budget = max(0, MAX_LLM_REQUESTS_PER_INSPECTION - requests_used)
        previous_report = state.get("final_report") or {}
        report = report_service.generate_report(
            agent_findings,
            validation_feedback=state.get("validation_feedback"),
            previous_provider=previous_report.get("report_source"),
            request_budget=request_budget,
        )
        if not isinstance(report, dict):
            raise TypeError("ReportService.generate_report must return a dictionary.")
        if report["report_source"] == "fallback":
            report["report"] = supervisor.build_local_fallback_report(
                agent_findings,
                report["report"].get("provider_error"),
            )
        provider_requests_used = report.pop("provider_requests_used")
        provider_duration = report.pop("provider_request_duration_s")
        attached_crop_ids = report.pop("attached_crop_ids")
        report_duration = time.perf_counter() - started
        provider = report.get("report_source")
        request_metric = f"{provider}_request_s" if provider in ("gemini", "groq") else "llm_request_s"
        prev_perf = state.get("performance", {})
        performance = {
            "report_generation_s": prev_perf.get("report_generation_s", 0.0) + report_duration,
            request_metric: prev_perf.get(request_metric, 0.0) + provider_duration,
        }
        print(f"[performance] report_generation={report_duration:.3f}s {request_metric}={provider_duration:.3f}s")
        return {
            "final_report": report,
            "report_attached_crop_ids": attached_crop_ids,
            "llm_request_count": requests_used + provider_requests_used,
            "performance": performance,
        }

    def validate_report(state: PCBInspectionState):
        return supervisor.validate_report(state)

    def route_after_validation(state: PCBInspectionState):
        if state.get("validation_feedback"):
            return "report_service"
        return END

    workflow = StateGraph(PCBInspectionState)
    workflow.add_node("detect", detect)
    workflow.add_node("region_analysis", analyse_regions)
    workflow.add_node("trace_analysis", analysis_node(trace_agent, "trace_findings", "trace_integrity"))
    workflow.add_node(
        "copper_analysis",
        analysis_node(
            copper_agent, "copper_findings", "copper_geometry",
            {"contextual_classes": {"Open_circuit", "Short"}},
        ),
    )
    workflow.add_node(
        "hole_edge_analysis",
        analysis_node(
            hole_edge_agent, "hole_edge_findings", "hole_edge_integrity",
            {"contextual_classes": {
                "Open_circuit", "Short", "Spur", "Spurious_copper"
            }},
        ),
    )
    workflow.add_node("board_analysis", analysis_node(board_agent, "board_findings", "board_assessment"))
    workflow.add_node("aggregate_specialists", aggregate_specialists)
    if report_service is not None:
        workflow.add_node("report_service", report_generation)
        workflow.add_node("validate_report", validate_report)

    workflow.add_edge(START, "detect")
    workflow.add_edge("detect", "region_analysis")
    workflow.add_conditional_edges(
        "region_analysis",
        route_specialists,
        {
            "trace_analysis": "trace_analysis",
            "copper_analysis": "copper_analysis",
            "hole_edge_analysis": "hole_edge_analysis",
            "board_analysis": "board_analysis",
        },
    )
    for node in (
        "trace_analysis", "copper_analysis",
        "hole_edge_analysis", "board_analysis",
    ):
        workflow.add_edge(node, "aggregate_specialists")

    if report_service is None:
        workflow.add_edge("aggregate_specialists", END)
    else:
        workflow.add_edge("aggregate_specialists", "report_service")
        workflow.add_edge("report_service", "validate_report")
        workflow.add_conditional_edges(
            "validate_report",
            route_after_validation,
            {"report_service": "report_service", END: END},
        )
    return workflow.compile()
