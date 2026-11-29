from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from concurrent.futures import ThreadPoolExecutor

from backend.services.detection_service import DetectionService

from backend.agents.trace_integrity_agent import TraceIntegrityAgent
from backend.agents.copper_geometry_agent import CopperGeometryAgent
from backend.agents.hole_edge_integrity_agent import HoleEdgeIntegrityAgent
from backend.agents.board_assessment_agent import BoardAssessmentAgent
from backend.agents.supervisor import SupervisorAgent

from backend.orchestration.graph import build_inspection_graph


class AgentService:

    def __init__(self):

        # Shared trained detector
        self.detector = DetectionService()

        # Ensure .env in demo/ is loaded for FastAPI and CLI callers
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")

        # Gemini is deliberately owned by the supervisor only.
        try:
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0,
                timeout=20,
                # SupervisorAgent implements the one bounded retry policy.
                max_retries=0,
            )
            self.gemini_configuration_error = None
        except Exception as error:
            # Local detection and OpenCV analysis must remain usable without a key.
            self.llm = None
            self.gemini_configuration_error = str(error)

        # Specialised agents
        self.trace_agent = TraceIntegrityAgent(self.detector)
        self.copper_agent = CopperGeometryAgent(self.detector)
        self.hole_edge_agent = HoleEdgeIntegrityAgent(self.detector)
        self.board_agent = BoardAssessmentAgent(self.detector)

        # Supervisor & pre-render executor for streaming main visualization
        self.supervisor = SupervisorAgent(self.llm, self.gemini_configuration_error)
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
            supervisor=self.supervisor,
        )