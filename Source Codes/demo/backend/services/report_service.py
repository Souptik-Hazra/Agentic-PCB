import base64
from collections import deque
import io
import json
import os
import threading
import time
import binascii

import cv2
import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from PIL import Image

MAX_LLM_REQUESTS_PER_INSPECTION = 3
MAX_LLM_REQUESTS_PER_MINUTE = 5
LLM_REQUEST_WINDOW_SECONDS = 60.0

PCB_DEFECT_CRITERIA = """
Inspect the exact predicted location and nearby PCB geometry. Apply only the
matching class definition; do not infer a defect from unrelated features.

Missing_hole: For this project's dataset convention, a visible hole/
aperture at the predicted pad location is the visual cue associated with
this class. Treat a clearly visible aperture at that exact candidate
location as supporting the Missing_hole prediction. Do not use holes
elsewhere in the crop as evidence; if the candidate location is unclear,
return INCONCLUSIVE.

Mouse_bite: An irregular notch or bite removes material from the PCB's
outer edge. Internal marks or normal board cut-outs are not mouse bites.

Open_circuit: A conductive trace is visibly broken or discontinuous along
its path. Normal spacing between separate traces is not an open circuit.

Short: Unintended copper physically bridges two otherwise separate
conductors. Close or parallel traces without a connecting bridge are not shorts.

Spur: A narrow, unintended copper projection extends from a trace or
conductive pattern. Normal bends, branches, and designed pads are not spurs.

Spurious_copper: Unintended isolated or irregular copper exists outside
the intended conductive pattern. Normal copper pours, planes, pads, and
traces are not spurious copper.

If the expected location, board edge, trace path, or conductor relationship
cannot be identified from the crop, return INCONCLUSIVE. Do not assume a
design reference or intended geometry that was not provided.
"""

_REQUEST_TIMESTAMPS = deque()
_REQUEST_RATE_LOCK = threading.Lock()


class ReportService:
    """Generate evidence-grounded inspection reports with LangChain chat models."""

    def __init__(self, llms=None, configuration_errors=None):
        self.parser = JsonOutputParser()
        self.llms = dict(llms) if llms is not None else {}
        self.configuration_errors = dict(configuration_errors or {})
        if llms is None:
            self._configure_providers()

    def _configure_providers(self):
        providers = (
            ("groq", ChatGroq, {
                "model": os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
                "temperature": 0,
                "timeout": 60,
                "max_retries": 0,
            }),
            ("gemini", ChatGoogleGenerativeAI, {
                "model": "gemini-3.5-flash-lite",
                "timeout": 60,
                "max_retries": 0,
            }),
        )
        for name, provider, options in providers:
            try:
                self.llms[name] = provider(**options)
            except Exception as error:
                self.configuration_errors[name] = self._classify_error(error, name)[0]

    @staticmethod
    def _compact_findings(agent_findings):
        summary = {}
        for key, finding in (agent_findings or {}).items():
            finding = finding or {}
            summary[finding.get("agent_name", key)] = {
                "defect_counts": finding.get("defect_counts", {}),
                "detections": [
                    {
                        "id": detection.get("detection_id"),
                        "class": detection.get("class_name") or "Unclassified anomaly",
                        "confidence": round(float(detection["confidence"]), 3) if detection.get("confidence") is not None else None,
                        "bbox": [round(float(value), 1) for value in detection.get("bbox", [])],
                        "verification": detection.get("verification", ""),
                    }
                    for detection in finding.get("filtered_detections", [])
                ],
                "analysis": finding.get("analysis", ""),
                "region_contexts": [
                    {
                        "region_id": context.get("region_id"),
                        "measurements": context.get("measurements", {}),
                        "observations": context.get("observations", []),
                        "uncertainty": context.get("uncertainty", []),
                        "reference_comparison": context.get("reference_comparison"),
                        "impact_assessment": context.get("impact_assessment"),
                    }
                    for context in finding.get("region_contexts", [])
                ],
            }
        return summary

    @staticmethod
    def gather_crops(agent_findings):
        gathered = []
        seen = set()
        for key in ("trace_integrity", "copper_geometry", "hole_edge_integrity", "board_assessment"):
            finding = (agent_findings or {}).get(key) or {}
            for crop in finding.get("crops", []):
                encoded = crop.get("base64")
                if not encoded:
                    continue
                detection_id = crop.get("detection_id")
                if (
                    not isinstance(detection_id, str)
                    or not detection_id.strip()
                    or detection_id != detection_id.strip()
                ):
                    raise ValueError("Report crop is missing a valid detection_id.")
                if detection_id in seen:
                    continue
                seen.add(detection_id)
                gathered.append(crop)
        return [ReportService._combine_crops(gathered)] if gathered else []

    @staticmethod
    def _combine_crops(crops):
        tile_width, tile_height = 640, 480
        background = (18, 26, 34)
        tiles = []

        for crop in crops:
            try:
                encoded = base64.b64decode(crop["base64"], validate=True)
            except (binascii.Error, TypeError, ValueError) as error:
                raise ValueError(f"Invalid report crop for {crop['detection_id']}.") from error
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Invalid report crop for {crop['detection_id']}.")
            height, width = image.shape[:2]
            scale = min(tile_width / width, tile_height / height)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            tile = np.full((tile_height, tile_width, 3), background, np.uint8)
            x, y = (tile_width - size[0]) // 2, (tile_height - size[1]) // 2
            tile[y:y + size[1], x:x + size[0]] = image
            label = f"{crop['detection_id']} | {crop.get('class_name') or 'Anomaly'}"
            cv2.rectangle(tile, (0, 0), (tile_width - 1, 34), (18, 26, 34), -1)
            cv2.putText(tile, label[:72], (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)

        if len(tiles) % 2:
            tiles.append(np.full_like(tiles[0], background))
        rows = [cv2.hconcat(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
        success, sheet = cv2.imencode(
            ".jpg", cv2.vconcat(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if not success:
            raise ValueError("Could not encode the report contact sheet.")
        return {"base64": base64.b64encode(sheet).decode("ascii"),
                "detection_ids": [crop["detection_id"] for crop in crops]}

    @staticmethod
    def _classify_error(error, provider_name):
        text = str(error).lower()
        provider = provider_name.capitalize()
        status = getattr(error, "status_code", None)
        payload_too_large = status == 413 or any(marker in text for marker in (
            "413", "payload too large", "request too large", "size limit",
            "maximum allowed size", "image request too large",
        ))
        image_input = payload_too_large or any(marker in text for marker in (
            "image", "inline_data", "media", "multimodal",
        ))
        if status == 429 or any(marker in text for marker in ("429", "quota", "resource_exhausted")):
            message = f"{provider} quota or rate limit was reached."
        elif status in (401, 403) or any(marker in text for marker in ("api key", "authentication", "401", "403")):
            message = f"{provider} authentication failed; check the configured API key."
        elif payload_too_large:
            message = f"{provider} image request exceeded the provider size limit."
        elif status == 404 or "model not found" in text:
            message = f"{provider} model is unavailable; verify the configured model ID."
        elif type(error).__name__ == "OutputParserException":
            message = f"{provider} returned invalid report JSON."
        elif type(error).__name__ == "ValidationError":
            message = f"{provider} rejected request data."
        elif status in (502, 503, 504):
            message = f"{provider} is temporarily unavailable."
        elif isinstance(status, int):
            message = f"{provider} request failed (HTTP {status})."
        else:
            message = f"{provider} request failed ({type(error).__name__})."
        return message, payload_too_large, image_input

    @staticmethod
    def _build_content(prompt, crops):
        content = [{"type": "text", "text": prompt}]
        if crops:
            sheet = crops[0]
            content.extend([{
                "type": "text",
                "text": (
                    "Each tile has its detection ID and predicted class printed in its top banner. "
                    "Read the banner on each tile; never infer IDs from position alone. "
                    f"Tiles are left-to-right, then top-to-bottom. IDs: {', '.join(sheet['detection_ids'])}."
                ),
            }, {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{sheet['base64']}"},
            }])
        return content

    @staticmethod
    def _resize_crops(crops, max_edge, quality):
        resized = []
        for crop in crops:
            image_data = base64.b64decode(crop["base64"], validate=True)
            with Image.open(io.BytesIO(image_data)) as source:
                image = source.convert("RGB")
            image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            resized.append({**crop, "base64": base64.b64encode(buffer.getvalue()).decode("ascii")})
        return resized

    @staticmethod
    def _response_text(response):
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part if isinstance(part, str) else part.get("text", "")
                for part in content
                if isinstance(part, (str, dict))
            )
        raise ValueError("The report provider returned non-text content.")

    def _wait_for_request_slot(self):
        while True:
            with _REQUEST_RATE_LOCK:
                now = time.monotonic()
                while (
                    _REQUEST_TIMESTAMPS
                    and now - _REQUEST_TIMESTAMPS[0] >= LLM_REQUEST_WINDOW_SECONDS
                ):
                    _REQUEST_TIMESTAMPS.popleft()
                if len(_REQUEST_TIMESTAMPS) < MAX_LLM_REQUESTS_PER_MINUTE:
                    _REQUEST_TIMESTAMPS.append(now)
                    return
                wait_seconds = LLM_REQUEST_WINDOW_SECONDS - (
                    now - _REQUEST_TIMESTAMPS[0]
                )
            time.sleep(max(wait_seconds, 0.01))

    def _build_prompt(self, agent_findings, crop_ids, validation_feedback):
        format_instructions = self.parser.get_format_instructions()
        feedback = (
            f"\n\nPREVIOUS REPORT FAILED VALIDATION. Fix these issues:\n{validation_feedback}\n"
            if validation_feedback
            else ""
        )
        return (
            "You are a senior PCB quality and reliability engineer. Produce a concise, evidence-grounded report.\n"
            f"Specialist findings (JSON):\n{json.dumps(self._compact_findings(agent_findings), indent=1)}\n"
            f"Attached crop IDs: {', '.join(crop_ids) or 'none'}.\n\n"
            "Rules:\n"
            "- Use only the specialist findings and attached crops; never invent IDs, classes, counts, coordinates, or measurements.\n"
            "- Match every crop using the ID and class printed inside its tile, not its position in the contact sheet.\n"
            "- Return exactly one visual_validation row for every attached crop, using that tile's exact ID and class.\n"
            "- Inspect the exact predicted location; unrelated features elsewhere in the crop are not evidence.\\n"
            f"{PCB_DEFECT_CRITERIA}\\n"
            "- Use only these status values: VISUAL_SUPPORTS_PREDICTION, VISUAL_CONTRADICTS_PREDICTION, INCONCLUSIVE, NOT_VISUALLY_INSPECTED. Contradiction is an observation, not a confirmed false positive or final rejection.\n"
            "- Never use 'false positive', 'confirmed defect', 'pass', or 'fail' as a visual status. Do not make final acceptance decisions.\n"
            "- For detections without a crop, use NOT_VISUALLY_INSPECTED and do not describe unseen image content.\n"
            "- If there are no detections, use an empty visual_validation and root_causes list, and give standard release guidance.\n"
            "- Phrase unverified root causes as possibilities. Do not invent board specifications.\n"
            "Return JSON with executive_summary (string), visual_validation (list of id, class, status, observation), "
            "root_causes (list), and actionable_recommendations (list).\n"
            f"{format_instructions}{feedback}"
        )

    @staticmethod
    def _result(source, report, attached_ids, request_duration, request_count):
        return {
            "report_source": source,
            "report": report,
            "attached_crop_ids": attached_ids,
            "provider_request_duration_s": request_duration,
            "provider_requests_used": request_count,
        }

    def generate_report(
        self,
        agent_findings,
        validation_feedback=None,
        previous_provider=None,
        request_budget=MAX_LLM_REQUESTS_PER_INSPECTION,
    ):
        request_budget = min(MAX_LLM_REQUESTS_PER_INSPECTION, max(0, int(request_budget)))
        providers = [
            (name, self.llms[name])
            for name in ("groq", "gemini")
            if self.llms.get(name) is not None
        ]
        if previous_provider:
            providers.sort(key=lambda item: item[0] == previous_provider)
        if not providers:
            configured = "; ".join(
                f"{name}: {error}" for name, error in sorted(self.configuration_errors.items())
            )
            error = (
                f"No AI provider is configured correctly. {configured}"
                if configured
                else "No AI report provider is configured."
            )
            return self._result("fallback", {"provider_error": error}, [], 0.0, 0)

        errors = []
        image_errors = []
        request_duration = 0.0
        request_count = 0
        for provider_index, (provider_name, llm) in enumerate(providers):
            try:
                crops = self.gather_crops(agent_findings)
            except ValueError as error:
                errors.append(str(error))
                break
            attached_ids = list(crops[0]["detection_ids"]) if crops else []
            prompt = self._build_prompt(agent_findings, attached_ids, validation_feedback)
            messages = [
                SystemMessage(content=(
                    "You are an expert PCB quality engineer. Ground every conclusion in the provided "
                    "specialist findings and images; state uncertainty explicitly."
                )),
                HumanMessage(content=self._build_content(prompt, crops)),
            ]
            text_only = False

            for attempt in range(4):
                if request_count >= request_budget:
                    break
                self._wait_for_request_slot()
                started = time.perf_counter()
                request_count += 1
                try:
                    response = llm.invoke(messages)
                    parsed = self.parser.parse(self._response_text(response))
                    if not isinstance(parsed, dict):
                        raise ValueError("The report response must be a JSON object.")
                    request_duration += time.perf_counter() - started
                    if text_only:
                        details = "; ".join(dict.fromkeys(image_errors))
                        parsed["provider_warning"] = (
                            "Image input was rejected by the vision providers"
                            f" ({details}); this report uses specialist findings only."
                        )
                    return self._result(
                        provider_name,
                        parsed,
                        [] if text_only else attached_ids,
                        request_duration,
                        request_count,
                    )
                except Exception as error:
                    request_duration += time.perf_counter() - started
                    safe_error, payload_too_large, image_input = (
                        self._classify_error(error, provider_name)
                    )
                    errors.append(safe_error)
                    if payload_too_large and attempt < 2 and crops:
                        edge, quality = ((768, 60), (384, 45))[attempt]
                        try:
                            crops = self._resize_crops(crops, edge, quality)
                        except (ValueError, OSError) as resize_error:
                            errors.append(
                                f"Could not resize the attached report crops ({type(resize_error).__name__})."
                            )
                            break
                        messages[1] = HumanMessage(content=self._build_content(prompt, crops))
                        continue
                    if crops and attempt < 3 and image_input:
                        image_errors.append(safe_error)
                        if provider_index < len(providers) - 1:
                            break
                        crops = []
                        attached_ids = []
                        text_only = True
                        prompt = self._build_prompt(agent_findings, [], validation_feedback)
                        prompt += "\nNo images were accepted. Do not claim visual inspection."
                        messages[1] = HumanMessage(content=self._build_content(prompt, crops))
                        continue
                    break
            if request_count >= request_budget:
                break

        if request_count >= request_budget:
            errors.append(
                f"Per-inspection LLM request limit ({MAX_LLM_REQUESTS_PER_INSPECTION}) reached."
            )
        error = " ".join(dict.fromkeys(errors)) or "All configured AI report providers failed."
        return self._result(
            "fallback",
            {"provider_error": error},
            [],
            request_duration,
            request_count,
        )
