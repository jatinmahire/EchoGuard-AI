"""
EchoGuard — System Health Monitor
Provides detailed health metrics for real-time system monitoring.

Endpoint: GET /health
"""

from datetime import datetime
from pydantic import BaseModel
from typing import Optional
from utils.config import Config


class HealthReport(BaseModel):
    """Comprehensive system health snapshot."""
    # Server
    server_status: str = "running"
    uptime_seconds: float = 0.0
    server_time: str = ""

    # Event counts
    audio_events_received: int = 0
    vision_events_received: int = 0
    alerts_generated: int = 0

    # Pipeline states
    audio_pipeline_status: str = "standby"
    vision_pipeline_status: str = "standby"
    decision_engine_status: str = "standby"
    voice_assistant_status: str = "standby"

    # Pipeline recovery
    audio_restart_count: int = 0
    vision_restart_count: int = 0
    audio_last_error: Optional[str] = None
    vision_last_error: Optional[str] = None
    camera_reconnect_count: int = 0
    audio_reconnect_count: int = 0

    # Mini-Omni2 reasoning server
    omni_server_status: str = "stopped"
    omni_restart_count: int = 0
    omni_last_error: Optional[str] = None

    # WebSocket
    connected_dashboards: int = 0

    # Event queue
    queue_pending: int = 0
    queue_total_enqueued: int = 0
    queue_total_processed: int = 0
    queue_total_dropped: int = 0

    # System
    version: str = "1.0.0"


def build_health_report(
    alert_store,
    ws_manager,
    pipeline_status: dict,
    event_queue=None,
    pipeline_recovery: dict = None,
    omni_recovery: dict = None,
) -> HealthReport:
    """
    Build a full health report from all system components.

    Args:
        alert_store: The AlertStore instance
        ws_manager: The WebSocketManager instance
        pipeline_status: Dict with audio/vision/decision_engine states
        event_queue: Optional EventQueue instance
        pipeline_recovery: Optional dict with restart counts and errors
        omni_recovery: Optional dict with omni server status

    Returns:
        HealthReport with all metrics populated
    """
    queue_stats = event_queue.stats if event_queue else {}
    recovery = pipeline_recovery or {}
    omni = omni_recovery or {}

    return HealthReport(
        server_status="running",
        uptime_seconds=round(alert_store.uptime, 1),
        server_time=datetime.now().isoformat(),

        audio_events_received=len(alert_store.audio_events),
        vision_events_received=len(alert_store.vision_events),
        alerts_generated=len(alert_store.alerts),

        audio_pipeline_status=pipeline_status.get("audio", "standby"),
        vision_pipeline_status=pipeline_status.get("vision", "standby"),
        decision_engine_status=pipeline_status.get("decision_engine", "standby"),
        voice_assistant_status=pipeline_status.get("voice_assistant", "standby"),

        audio_restart_count=recovery.get("audio_restart_count", 0),
        vision_restart_count=recovery.get("vision_restart_count", 0),
        audio_last_error=recovery.get("audio_last_error"),
        vision_last_error=recovery.get("vision_last_error"),
        camera_reconnect_count=recovery.get("camera_reconnect_count", 0),
        audio_reconnect_count=recovery.get("audio_reconnect_count", 0),

        omni_server_status=omni.get("omni_server_status", "stopped"),
        omni_restart_count=omni.get("omni_restart_count", 0),
        omni_last_error=omni.get("omni_last_error"),

        connected_dashboards=ws_manager.client_count,

        queue_pending=queue_stats.get("pending", 0),
        queue_total_enqueued=queue_stats.get("total_enqueued", 0),
        queue_total_processed=queue_stats.get("total_processed", 0),
        queue_total_dropped=queue_stats.get("total_dropped", 0),
    )
