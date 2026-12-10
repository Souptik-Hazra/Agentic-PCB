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

        # Shared trained detector
        self.detector = DetectionService()

        # Ensure .env in demo/ is loaded for FastAPI and CLI callers
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")

        # Specialised agents
        self.trace_agent = TraceIntegrityAgent(self.detector)
        self.copper_agent = CopperGeometryAgent(self.detector)
        self.hole_edge_agent = HoleEdgeIntegrityAgent(self.detector)
        self.board_agent = BoardAssessmentAgent(self.detector)

        # Optional normal-only anomaly pathway; never fabricate an untrained model.
        checkpoint = os.getenv("PCB_ANOMALY_CHECKPOINT")
        self.anomaly_service = None
        if checkpoint:
            try:
                if not Path(checkpoint).is_file():
                    raise FileNotFoundError("configured checkpoint does not exist")
                self.anomaly_service = PatchCoreService(checkpoint)
            except Exception as error:
                # The optional anomaly pathway must never prevent the known
                # detector and the rest of the application from starting.
                print(f"[anomaly] pathway disabled ({type(error).__name__})")

        # Report service and pre-render worker for the streaming visualization
        self.report_service = ReportService()
        self.supervisor = SupervisorAgent()
        self.report_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="pcb-render",
        )

        # LangGraph workflow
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