"""
EchoGuard — FastAPI Backend Server
Provides REST APIs for the AI engine and WebSocket for the dashboard.

Endpoints:
    POST /event/audio      — receive audio detection events (queued)
    POST /event/vision     — receive vision detection events (queued)
    POST /alert            — receive confirmed emergency alerts
    POST /pipeline/status  — AI engine reports its pipeline status
    GET  /status           — system status summary
    GET  /health           — detailed health metrics
    GET  /events           — recent event history
    GET  /alerts           — recent alert history
    WS   /ws               — real-time WebSocket for dashboard
"""

import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional

from backend.websocket_manager import WebSocketManager
from backend.alerts import AudioEvent, VisionEvent, Alert, SystemStatus, AlertStore
from backend.event_queue import EventQueue
from backend.system_health import build_health_report
from utils.logger import get_logger
from utils.config import Config
from ai_engine.demo_mode import DemoSimulator
from ai_engine.cough_trainer import CoughTrainer

log = get_logger("SERVER")

# ── Shared State ─────────────────────────────────────────────────
ws_manager = WebSocketManager()
alert_store = AlertStore()
event_queue = EventQueue(max_size=Config.EVENT_QUEUE_MAX_SIZE)

# ── Pipeline status (updated by AI engine at runtime) ────────────
pipeline_status = {
    "audio": "standby",
    "vision": "standby",
    "decision_engine": "standby",
    "voice_assistant": "standby",
    "omni": "standby",
}

# ── Demo Mode Simulator ──────────────────────────────────────
demo_simulator = DemoSimulator(ws_manager, alert_store)

# ── Cough Training System ────────────────────────────────────
cough_trainer = CoughTrainer()


# ── Pipeline Status Update Model ─────────────────────────────────
class PipelineStatusUpdate(BaseModel):
    """AI engine sends this to report pipeline status changes."""
    audio: Optional[str] = None
    vision: Optional[str] = None
    decision_engine: Optional[str] = None
    voice_assistant: Optional[str] = None
    omni: Optional[str] = None


# ══════════════════════════════════════════════════════════════════
#  QUEUE EVENT HANDLERS
#  These are called by the background queue worker for each event.
# ══════════════════════════════════════════════════════════════════

async def _handle_audio_event(data: dict):
    """Queue handler: store audio event and broadcast to dashboards."""
    event = AudioEvent(**data)
    entry = alert_store.add_audio_event(event)
    log.info(f"Audio event: {event.event} [{event.severity}] (confidence: {event.confidence:.2f})")
    await ws_manager.broadcast({"type": "audio_event", "data": entry})


async def _handle_vision_event(data: dict):
    """Queue handler: store vision event and broadcast to dashboards."""
    event = VisionEvent(**data)
    entry = alert_store.add_vision_event(event)
    log.info(f"Vision event: {event.event} [{event.severity}] (confidence: {event.confidence:.2f})")
    await ws_manager.broadcast({"type": "vision_event", "data": entry})


# ── App Lifespan ─────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(f"EchoGuard backend starting on {Config.SERVER_HOST}:{Config.SERVER_PORT}")
    log.info("Endpoints: /event/audio, /event/vision, /alert, /pipeline/status, /status, /health, /ws")

    # Start the async event queue worker
    event_queue.set_handlers(on_audio=_handle_audio_event, on_vision=_handle_vision_event)
    await event_queue.start()

    yield

    # Shutdown: stop queue worker
    await event_queue.stop()
    log.info("EchoGuard backend shutting down")


# ── FastAPI App ──────────────────────────────────────────────────
app = FastAPI(
    title="EchoGuard API",
    description="AI Patient Monitoring System — Backend API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow dashboard connections
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Logging Middleware ───────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every incoming request with timing."""
    start = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 1)

    path = request.url.path
    if not path.startswith("/static"):
        log.info(f"{request.method} {path} → {response.status_code} ({duration_ms}ms)")

    return response


# ── Global Error Handler ────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal server error"},
    )


# ── Serve Dashboard Static Files ────────────────────────────────
webapp_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "webapp")
if os.path.isdir(webapp_path):
    app.mount("/static", StaticFiles(directory=webapp_path), name="static")

# ── Serve Evidence Snapshots ────────────────────────────────────
snapshots_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "snapshots")
os.makedirs(snapshots_path, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=snapshots_path), name="snapshots")


# ══════════════════════════════════════════════════════════════════
#  REST API ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    """Serve the dashboard or return API info."""
    index_path = os.path.join(webapp_path, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"message": "EchoGuard API is running", "docs": "/docs"}


@app.post("/event/audio")
async def receive_audio_event(event: AudioEvent):
    """
    Receive an audio detection event from the AI audio pipeline.
    Pushes to the async queue for non-blocking processing.
    """
    queued = await event_queue.push_audio(event.model_dump())
    if queued:
        return {"status": "queued", "event": event.event, "severity": event.severity}
    else:
        return JSONResponse(
            status_code=503,
            content={"status": "queue_full", "message": "Event queue is full, event dropped"},
        )


@app.post("/event/vision")
async def receive_vision_event(event: VisionEvent):
    """
    Receive a vision detection event from the AI camera pipeline.
    Pushes to the async queue for non-blocking processing.
    """
    queued = await event_queue.push_vision(event.model_dump())
    if queued:
        return {"status": "queued", "event": event.event, "severity": event.severity}
    else:
        return JSONResponse(
            status_code=503,
            content={"status": "queue_full", "message": "Event queue is full, event dropped"},
        )


@app.post("/alert")
async def receive_alert(alert: Alert):
    """
    Receive a confirmed emergency alert from the decision engine.
    Alerts bypass the queue — they are always processed immediately.
    """
    entry = alert_store.add_alert(alert)
    log.warning(f"🚨 ALERT: {alert.alert_type} — {alert.severity} (confidence: {alert.confidence:.2f})")

    await ws_manager.broadcast({
        "type": "alert",
        "data": entry,
    })

    return {"status": "alert_received", "alert": entry}


@app.post("/pipeline/status")
async def update_pipeline_status(update: PipelineStatusUpdate):
    """
    AI engine reports its pipeline status.
    Broadcasts status change to all connected dashboards.
    """
    changed = []
    if update.audio is not None:
        pipeline_status["audio"] = update.audio
        changed.append(f"audio={update.audio}")
    if update.vision is not None:
        pipeline_status["vision"] = update.vision
        changed.append(f"vision={update.vision}")
    if update.decision_engine is not None:
        pipeline_status["decision_engine"] = update.decision_engine
        changed.append(f"engine={update.decision_engine}")
    if update.voice_assistant is not None:
        pipeline_status["voice_assistant"] = update.voice_assistant
        changed.append(f"voice={update.voice_assistant}")
    if update.omni is not None:
        pipeline_status["omni"] = update.omni
        changed.append(f"omni={update.omni}")

    if changed:
        log.info(f"Pipeline status updated: {', '.join(changed)}")
        await ws_manager.broadcast({
            "type": "pipeline_status",
            "data": pipeline_status,
        })

    return {"status": "updated", "pipelines": pipeline_status}


@app.get("/status")
async def get_status():
    """Return current system status summary."""
    return SystemStatus(
        status="running",
        audio_pipeline=pipeline_status["audio"],
        vision_pipeline=pipeline_status["vision"],
        decision_engine=pipeline_status["decision_engine"],
        voice_assistant=pipeline_status["voice_assistant"],
        omni=pipeline_status["omni"],
        connected_dashboards=ws_manager.client_count,
        total_alerts=len(alert_store.alerts),
        uptime_seconds=round(alert_store.uptime, 1),
    ).model_dump()


@app.get("/health")
async def get_health():
    """
    Detailed system health report for monitoring.
    Returns server status, pipeline states, event counts, queue stats,
    and pipeline recovery info (restart counts, last errors).
    """
    # Try to get recovery stats from the AI controller
    recovery = {}
    omni = {}
    try:
        import sys
        main_module = sys.modules.get("__main__")
        if main_module and hasattr(main_module, "get_controller"):
            controller = main_module.get_controller()
        else:
            from main import get_controller
            controller = get_controller()
        if controller:
            recovery = controller.recovery_stats
            omni = controller.omni_recovery
    except Exception:
        pass  # Server running standalone without main.py

    report = build_health_report(
        alert_store=alert_store,
        ws_manager=ws_manager,
        pipeline_status=pipeline_status,
        event_queue=event_queue,
        pipeline_recovery=recovery,
        omni_recovery=omni,
    )
    return report.model_dump()


@app.get("/events")
async def get_events():
    """Return recent events (audio + vision) for the event log."""
    return {"events": alert_store.get_recent_events()}


@app.get("/alerts")
async def get_alerts():
    """Return recent confirmed alerts for the alert feed."""
    return {"alerts": alert_store.get_recent_alerts()}


# ══════════════════════════════════════════════════════════════════
#  DEMO MODE ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.post("/demo/start")
async def demo_start():
    """Start the demo event simulator."""
    if demo_simulator.is_running:
        return {"status": "already_running", "message": "Demo mode is already active"}
    demo_simulator.start()
    return {"status": "started", "message": "Demo mode activated — generating simulated events"}


@app.post("/demo/stop")
async def demo_stop():
    """Stop the demo event simulator."""
    if not demo_simulator.is_running:
        return {"status": "not_running", "message": "Demo mode is not active"}
    demo_simulator.stop()
    return {"status": "stopped", "message": "Demo mode deactivated"}


@app.get("/demo/status")
async def demo_status():
    """Get demo simulator status and stats."""
    return demo_simulator.stats


# ══════════════════════════════════════════════════════════════════
#  COUGH TRAINING ENDPOINTS
# ══════════════════════════════════════════════════════════════════

class CoughRecordRequest(BaseModel):
    label: str = "cough"  # "cough" or "not_cough"
    duration: float = 3.0

@app.post("/cough/record")
async def cough_record(req: CoughRecordRequest):
    """Record a cough or background sample from the microphone."""
    if req.label not in ("cough", "not_cough"):
        return JSONResponse(status_code=400, content={"error": "Label must be 'cough' or 'not_cough'"})
    if cough_trainer.is_recording:
        return JSONResponse(status_code=409, content={"error": "Already recording"})

    import asyncio
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, cough_trainer.capture_from_mic, req.label, req.duration)
    return result


@app.post("/cough/train")
async def cough_train():
    """Train the cough model on all collected samples."""
    import asyncio
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, cough_trainer.train_model)
    return result


@app.get("/cough/status")
async def cough_status():
    """Get cough training system status."""
    return cough_trainer.get_status()


@app.get("/cough/samples")
async def cough_samples():
    """List all cough training sample counts."""
    return cough_trainer.get_sample_counts()


# ══════════════════════════════════════════════════════════════════
#  WEBSOCKET ENDPOINT
# ══════════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time dashboard communication.
    Dashboard connects here to receive live alerts and events.
    """
    await ws_manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
