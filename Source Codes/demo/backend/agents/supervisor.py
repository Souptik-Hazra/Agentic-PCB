import json
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser


class SupervisorAgent:
    """The Supervisor Agent that inspects local findings and multimodal defect images."""

    def __init__(self, llm, configuration_error=None):
        self.parser = JsonOutputParser()
        self.configuration_error = configuration_error
        self.llm = llm

    @staticmethod
    def _compact_findings_for_llm(agent_findings):
        """Create a concise, token-efficient summary for LLM prompt."""
        summary = {}
        for key, finding in agent_findings.items():
            compact_dets = []
            for d in finding.get("filtered_detections", []):
                compact_dets.append({
                    "id": d.get("detection_id"),
                    "class": d.get("class_name"),
                    "conf": round(float(d.get("confidence", 0.0)), 3),
                    "bbox": [round(float(c), 1) for c in d.get("bbox", [])],
                    "verification": d.get("verification", ""),
                })
            summary[finding.get("agent_name", key)] = {
                "defect_counts": finding.get("defect_counts", {}),
                "detections": compact_dets,
                "analysis": finding.get("analysis", ""),
            }
        return summary

    @staticmethod
    def gather_crops(agent_findings, max_crops=4):
        gathered = []
        seen_ids = set()
        for agent_key in ("trace_integrity", "copper_geometry", "hole_edge_integrity", "board_assessment"):
            agent_data = agent_findings.get(agent_key, {})
            for crop in agent_data.get("crops", []):
                det_id = crop.get("detection_id")
                b64 = crop.get("base64")
                if not b64:
                    continue
                dedup_key = det_id or b64
                if dedup_key in seen_ids:
                    continue
                seen_ids.add(dedup_key)
                gathered.append(crop)
                if len(gathered) >= max_crops:
                    return gathered
        return gathered

    @staticmethod
    def _is_transient(error):
        text = str(error).lower()
        return "503" in text or "unavailable" in text or "service unavailable" in text

    @staticmethod
    def user_safe_error(error):
        """Avoid exposing large provider payloads or configuration details in the UI."""
        text = str(error).lower()
        if "429" in text or "resource_exhausted" in text or "quota" in text:
            return "Gemini quota is exhausted. Local OpenCV active verification remains available."
        if "api key" in text or "authentication" in text or "unauthenticated" in text:
            return "Gemini authentication is not configured. Local OpenCV active verification remains available."
        if "invalid" in text or "400" in text:
            return "Gemini rejected the request. Local OpenCV active verification remains available."
        if SupervisorAgent._is_transient(error):
            return "Gemini is temporarily unavailable. Local OpenCV active verification remains available."
        return "Gemini could not generate a report. Local OpenCV active verification remains available."

    def generate_local_fallback_report(self, agent_findings):
        """Generate a structured local report when Gemini is not configured or offline."""
        confirmed_defects = []
        unverified_defects = []

        for agent_key, finding in agent_findings.items():
            for det in finding.get("filtered_detections", []):
                ver = det.get("verification", "")
                item = f"{det.get('class_name')} ({det.get('detection_id')}) — {ver}"
                if "CONFIRMED" in ver.upper():
                    confirmed_defects.append(item)
                else:
                    unverified_defects.append(item)

        total_issues = sum(
            sum(f.get("defect_counts", {}).values()) for f in agent_findings.values()
        )

        return {
            "status": "Local OpenCV active verification complete.",
            "executive_summary": (
                f"Inspection identified {total_issues} candidate anomalies across local specialist agents. "
                f"Active OpenCV geometry verification confirmed {len(confirmed_defects)} critical defects "
                f"and flagged {len(unverified_defects)} low-risk or ambiguous anomalies."
            ),
            "verified_critical_defects": confirmed_defects or ["None confirmed."],
            "unverified_or_low_risk": unverified_defects or ["None."],
        }

    def reason(self, agent_findings, validation_feedback=None):
        crops = self.gather_crops(agent_findings)

        if self.llm is None:
            fallback = self.generate_local_fallback_report(agent_findings)
            fallback["gemini_error"] = self.user_safe_error(self.configuration_error)
            return {
                "report_source": "fallback",
                "report": fallback,
                "gemini_request_duration_s": 0.0,
            }

        compact_summary = self._compact_findings_for_llm(agent_findings)
        request_duration = 0.0
        format_instructions = self.parser.get_format_instructions()

        feedback_block = (
            f"\n\nPREVIOUS OUTPUT FAILED VALIDATION — FIX THESE EXACT ISSUES:\n{validation_feedback}\n"
            if validation_feedback
            else ""
        )

        prompt_text = (
            f"You are the Senior PCB Quality & Reliability Engineer. You are provided with:\n"
            f"1. Specialist findings with OpenCV active verification (JSON below).\n"
            f"2. Cropped visual defect patches (up to 4 key defects, labeled by detection id).\n\n"
            f"Specialist summary:\n{json.dumps(compact_summary, indent=1)}\n\n"
            f"STRICT GROUNDING & ANTI-HALLUCINATION RULES:\n"
            f"- Base EVERY claim strictly on the JSON above and the attached image crops. Do NOT invent detection IDs, defect classes, counts, bounding boxes, coordinates, zone names, confidence scores, or OpenCV measurements that are not present in the JSON.\n"
            f"- Only claim visual confirmation for detection IDs that have an attached image crop above. For any detection without an attached crop, explicitly mark visual status as 'Not visually inspected (no crop attached)' and rely only on its JSON verification field.\n"
            f"- If a crop is blurry, ambiguous, or does not clearly show the reported defect, state 'Inconclusive' or 'Possible false positive' — never fabricate visual details you cannot clearly see.\n"
            f"- If zero defects are present in the JSON, report 0 defects clearly, set visual_validation to [], root_causes to [], and actionable_recommendations to standard pass/release guidance. Do NOT invent defects.\n"
            f"- Distinguish verified facts (from JSON/crops) from potential root causes (explicitly phrase root causes as 'Possible cause:' rather than stating unverified factory conditions as fact).\n"
            f"- Do NOT invent board specifications (e.g., layer count, substrate material, IPC class, line/space width, or process parameters) unless given.\n\n"
            f"Keep your report concise and factual in structured JSON with keys:\n"
            f"executive_summary, visual_validation (list of objects with id, class, status, observation), root_causes, actionable_recommendations.\n"
            f"{format_instructions}"
            f"{feedback_block}"
        )

        # Build multimodal message with defect images and labels
        content = [{"type": "text", "text": prompt_text}]
        for crop in crops:
            content.append({
                "type": "text",
                "text": f"Defect patch {crop.get('detection_id', 'ROI')} ({crop.get('class_name', '')}):",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{crop['base64']}"},
            })

        for attempt in range(2):
            started = time.perf_counter()
            try:
                messages = [
                    SystemMessage(
                        content=(
                            "You are an expert PCB Quality Engineer performing strict, evidence-grounded validation. "
                            "Never hallucinate or extrapolate unprovided detections, measurements, coordinates, or visual details. "
                            "If evidence is missing or unclear, state that explicitly."
                        )
                    ),
                    HumanMessage(content=content),
                ]
                response = self.llm.invoke(messages)
                request_duration += time.perf_counter() - started
                parsed_report = self.parser.parse(response.content)
                return {
                    "report_source": "gemini",
                    "report": parsed_report,
                    "gemini_request_duration_s": request_duration,
                }
            except Exception as error:
                request_duration += time.perf_counter() - started
                if not self._is_transient(error) or attempt == 1:
                    fallback = self.generate_local_fallback_report(agent_findings)
                    fallback["gemini_error"] = self.user_safe_error(error)
                    return {
                        "report_source": "fallback",
                        "report": fallback,
                        "gemini_request_duration_s": request_duration,
                    }
                time.sleep(1)
