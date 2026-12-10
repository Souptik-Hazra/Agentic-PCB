from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from backend.services.detection_service import DetectionService
from backend.agents.trace_integrity_agent import TraceIntegrityAgent
from backend.agents.copper_geometry_agent import CopperGeometryAgent
from backend.agents.hole_edge_integrity_agent import HoleEdgeIntegrityAgent
from backend.agents.board_assessment_agent import BoardAssessmentAgent
from backend.agents.supervisor import SupervisorAgent
from backend.services.report_service import ReportService
from backend.services.patchcore_service import PatchCoreService
from backend.orchestration.graph import build_inspection_graph


class AgentService:
    def __init__(self):
        self.detector = DetectionService()
        demo_dir = Path(__file__).resolve().parents[2]
        load_dotenv(demo_dir / ".env")

        self.trace_agent = TraceIntegrityAgent(self.detector)
        self.copper_agent = CopperGeometryAgent(self.detector)
        self.hole_edge_agent = HoleEdgeIntegrityAgent(self.detector)
        self.board_agent = BoardAssessmentAgent(self.detector)

        # Default to demo/anomaly_model; PCB_ANOMALY_MODEL_DIR can override it.
        artifact_dir = Path(os.getenv("PCB_ANOMALY_MODEL_DIR", demo_dir / "anomaly_model"))
        self.anomaly_service = None
        if artifact_dir.is_dir():
            try:
                self.anomaly_service = PatchCoreService(artifact_dir)
                print(f"[anomaly] loaded model from {artifact_dir}")
            except Exception as error:
                print(f"[anomaly] pathway disabled ({type(error).__name__}: {error})")
        else:
            print(f"[anomaly] model folder not found: {artifact_dir}; pathway disabled")

        self.report_service = ReportService()
        self.supervisor = SupervisorAgent()
        self.report_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pcb-render")
        self.full_graph = build_inspection_graph(
            detector=self.detector,
            trace_agent=self.trace_agent,
            copper_agent=self.copper_agent,
            hole_edge_agent=self.hole_edge_agent,
            board_agent=self.board_agent,
            report_service=self.report_service,
            supervisor=self.supervisor,
            anomaly_service=self.anomaly_service,
        )
