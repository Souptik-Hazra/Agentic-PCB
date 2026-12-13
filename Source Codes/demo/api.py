import io
import json
import base64
import hashlib
import threading
import time
import os
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from backend.services.agent_service import AgentService
from backend.services.visualization_service import draw_predictions
from backend.services.cache_service import CacheService
from dotenv import load_dotenv
from pathlib import Path

# Load the demo environment before Redis and cache-version settings are read.
load_dotenv(Path(__file__).resolve().parent / ".env")

app = FastAPI(title="PCB Inspection API")
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_agent_service = None
_service_lock = threading.Lock()
_cache_service = None
_cache_lock = threading.Lock()


def get_cache_service():
    global _cache_service
    if _cache_service is None:
        with _cache_lock:
            if _cache_service is None:
                _cache_service = CacheService()
    return _cache_service


def inspection_cache_key(image_rgb, threshold):
    digest = hashlib.sha256()
    digest.update(str(image_rgb.shape).encode("ascii"))
    digest.update(image_rgb.tobytes())
    digest.update(f"|threshold={threshold:.6f}".encode("ascii"))
    digest.update(os.getenv("PCB_MODEL_CACHE_VERSION", "v1").encode("utf-8"))
    return f"pcb:inspection:{digest.hexdigest()}"


def get_service():
    global _agent_service
    if _agent_service is None:
        with _service_lock:
            if _agent_service is None:
                _agent_service = AgentService()
    return _agent_service


def to_base64_jpeg(np_img):
    pil_img = Image.fromarray(np_img.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def serialize_agent_findings(findings):
    img_b64 = None
    if "annotated_image" in findings and isinstance(findings["annotated_image"], np.ndarray):
        img_b64 = to_base64_jpeg(findings["annotated_image"])
    opencv_img_b64 = None
    if "opencv_image" in findings and isinstance(findings["opencv_image"], np.ndarray):
        opencv_img_b64 = to_base64_jpeg(findings["opencv_image"])
    return {
        "agent_name": findings.get("agent_name"),
        "assigned_classes": findings.get("assigned_classes", []),
        "filtered_detections": findings.get("filtered_detections", []),
        "image_base64": img_b64,
        "opencv_image_base64": opencv_img_b64,
        "opencv_evidence": findings.get("opencv_evidence", []),
        "analysis": findings.get("analysis", ""),
    }


def _sse_event(event_name, payload):
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


async def _read_rgb_image(file: UploadFile, threshold: float):
    if not (0.0 < threshold <= 1.0):
        raise HTTPException(status_code=400, detail="threshold must be between 0.0 and 1.0.")
    contents = await file.read(MAX_IMAGE_SIZE_BYTES + 1)
    if len(contents) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 5 MB upload limit.")
    try:
        with Image.open(io.BytesIO(contents)) as source_image:
            width, height = source_image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the supported pixel limit.",
                )
            pil_img = source_image.convert("RGB")
    except Image.DecompressionBombError as err:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the supported pixel limit.",
        ) from err
    except OSError as err:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {err}") from err
    return np.array(pil_img, dtype=np.uint8)


_NODE_TO_AGENT = {
    "trace_analysis": ("trace_integrity", "trace_findings"),
    "copper_analysis": ("copper_geometry", "copper_findings"),
    "hole_edge_analysis": ("hole_edge_integrity", "hole_edge_findings"),
    "board_analysis": ("board_assessment", "board_findings"),
}


@app.post("/api/detect/stream")
async def detect_pcb_stream(file: UploadFile = File(...), threshold: float = 0.6):
    image_rgb = await _read_rgb_image(file, threshold)

    def event_stream():
        started = time.perf_counter()
        detections = []
        performance = {}
        final_report = None
        main_img_future = None
        completion_sent = False
        cache = get_cache_service()
        cache_key = inspection_cache_key(image_rgb, threshold)
        lock_key = f"{cache_key}:lock"
        lock_token = None
        cache_events = []

        def emit(event_name, payload):
            cache_events.append({"event": event_name, "data": payload})
            return _sse_event(event_name, payload)

        def replay(events):
            for item in events:
                if not isinstance(item, dict) or not isinstance(item.get("event"), str):
                    continue
                payload = item.get("data", {})
                if item["event"] == "complete" and isinstance(payload, dict):
                    payload = dict(payload)
                    performance_data = dict(payload.get("performance") or {})
                    performance_data["total_inspection_s"] = time.perf_counter() - started
                    performance_data["cache_hit"] = True
                    payload["performance"] = performance_data
                yield _sse_event(item["event"], payload)

        try:
            cached_events = cache.get_json(cache_key)
            if isinstance(cached_events, list):
                yield from replay(cached_events)
                return

            lock_token = cache.acquire_lock(lock_key)
            if cache.enabled and lock_token is None:
                cached_events = cache.wait_for_json(cache_key, timeout_seconds=120.0)
                if isinstance(cached_events, list):
                    yield from replay(cached_events)
                    return
                # The original worker may have failed or its lock may have expired.
                # Retry once before proceeding with an uncached inspection.
                lock_token = cache.acquire_lock(lock_key)

            service = get_service()
            for update in service.full_graph.stream(
                {"image": image_rgb, "threshold": threshold},
                stream_mode="updates",
            ):
                for node_name, node_output in update.items():
                    if not isinstance(node_output, dict):
                        continue

                    if "performance" in node_output and isinstance(node_output["performance"], dict):
                        performance.update(node_output["performance"])

                    if node_name == "detect":
                        detections = node_output.get("detections", [])
                        main_img_future = service.report_executor.submit(draw_predictions, image_rgb, detections)

                    elif node_name in _NODE_TO_AGENT:
                        agent_key, findings_key = _NODE_TO_AGENT[node_name]
                        findings = node_output.get(findings_key)
                        if findings is not None:
                            yield emit("agent", {
                                "agent_key": agent_key,
                                "findings": serialize_agent_findings(findings),
                            })

                    elif node_name == "aggregate_specialists":
                        detections = node_output.get("detections", detections)
                        annotated_main = main_img_future.result() if main_img_future else draw_predictions(image_rgb, detections)
                        yield emit("overall", {
                            "image_base64": to_base64_jpeg(annotated_main),
                            "detections": detections,
                        })

                    elif node_name == "report_service":
                        final_report = node_output.get("final_report")

                    elif node_name == "validate_report":
                        if "final_report" in node_output:
                            final_report = node_output["final_report"]
                        if not node_output.get("validation_feedback"):
                            performance["total_inspection_s"] = time.perf_counter() - started
                            completion_sent = True
                            yield emit("complete", {
                                "final_report": final_report,
                                "performance": {**performance, "cache_hit": False},
                            })

            if not completion_sent:
                performance["total_inspection_s"] = time.perf_counter() - started
                yield emit("complete", {
                    "final_report": final_report,
                    "performance": {**performance, "cache_hit": False},
                })

            if cache_events and cache_events[-1]["event"] == "complete":
                cache.set_json(cache_key, cache_events)

        except Exception as exc:
            import logging
            logging.exception("PCB inspection pipeline failed")
            yield _sse_event("error", {"detail": str(exc)})
        finally:
            cache.release_lock(lock_key, lock_token)
            if main_img_future is not None and not main_img_future.done():
                main_img_future.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
