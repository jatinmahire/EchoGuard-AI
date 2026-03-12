"""
EchoGuard — Alert Models & Store
Defines alert data structures and provides an in-memory alert store.
Includes auto-severity classification based on event type.
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field
from utils.config import Config


# ── Pydantic Models (API request/response schemas) ──────────────

class AudioEvent(BaseModel):
    """Incoming audio detection event from the AI engine."""
    event: str = Field(..., description="Event type: cough, impact_sound, distress_voice, etc.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence 0-1")
    severity: Optional[str] = None
    timestamp: Optional[str] = None

    def model_post_init(self, __context):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
        # Auto-classify severity if not provided
        if self.severity is None:
            self.severity = Config.SEVERITY_MAP.get(self.event, Config.SEVERITY_LOW)


class VisionEvent(BaseModel):
    """Incoming vision detection event from the AI engine."""
    event: str = Field(..., description="Event type: possible_fall, standing_on_bed, etc.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: Optional[str] = None
    timestamp: Optional[str] = None

    def model_post_init(self, __context):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
        if self.severity is None:
            self.severity = Config.SEVERITY_MAP.get(self.event, Config.SEVERITY_MEDIUM)


class Alert(BaseModel):
    """Confirmed emergency alert from the decision engine."""
    alert_type: str = Field(..., description="Alert type: Fall Detected, Distress Call, etc.")
    severity: Optional[str] = Field(default=None, description="low / medium / high / critical")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = Field(default="decision_engine", description="Which module generated this alert")
    bed_id: Optional[int] = Field(default=None, description="Hospital bed number")
    timestamp: Optional[str] = None

    def model_post_init(self, __context):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()
        # Auto-classify severity from alert_type if not explicitly set
        if self.severity is None:
            self.severity = Config.SEVERITY_MAP.get(self.alert_type, Config.SEVERITY_HIGH)


class SystemStatus(BaseModel):
    """System status response."""
    status: str = "running"
    audio_pipeline: str = "standby"
    vision_pipeline: str = "standby"
    decision_engine: str = "standby"
    voice_assistant: str = "standby"
    omni: str = "stopped"
    connected_dashboards: int = 0
    total_alerts: int = 0
    uptime_seconds: float = 0.0


# ── In-Memory Alert Store ────────────────────────────────────────

class AlertStore:
    """
    In-memory store for events and alerts.
    Keeps the last N entries for the dashboard event log.
    Tracks lifetime counters for health monitoring.
    """

    MAX_HISTORY = 100

    def __init__(self):
        self.audio_events: List[dict] = []
        self.vision_events: List[dict] = []
        self.alerts: List[dict] = []
        self.start_time: datetime = datetime.now()
        # Lifetime counters (don't reset when history is trimmed)
        self.total_audio_count: int = 0
        self.total_vision_count: int = 0
        self.total_alert_count: int = 0

    def add_audio_event(self, event: AudioEvent) -> dict:
        entry = event.model_dump()
        entry["type"] = "audio"
        self.audio_events.append(entry)
        self.total_audio_count += 1
        if len(self.audio_events) > self.MAX_HISTORY:
            self.audio_events.pop(0)
        return entry

    def add_vision_event(self, event: VisionEvent) -> dict:
        entry = event.model_dump()
        entry["type"] = "vision"
        self.vision_events.append(entry)
        self.total_vision_count += 1
        if len(self.vision_events) > self.MAX_HISTORY:
            self.vision_events.pop(0)
        return entry

    def add_alert(self, alert: Alert) -> dict:
        entry = alert.model_dump()
        self.alerts.append(entry)
        self.total_alert_count += 1
        if len(self.alerts) > self.MAX_HISTORY:
            self.alerts.pop(0)
        return entry

    # ── Raw dict methods (used by demo simulator) ────────────────

    def add_audio_event_raw(self, data: dict) -> dict:
        """Add a raw audio event dict (no Pydantic validation)."""
        data.setdefault("type", "audio")
        self.audio_events.append(data)
        self.total_audio_count += 1
        if len(self.audio_events) > self.MAX_HISTORY:
            self.audio_events.pop(0)
        return data

    def add_vision_event_raw(self, data: dict) -> dict:
        """Add a raw vision event dict (no Pydantic validation)."""
        data.setdefault("type", "vision")
        self.vision_events.append(data)
        self.total_vision_count += 1
        if len(self.vision_events) > self.MAX_HISTORY:
            self.vision_events.pop(0)
        return data

    def add_alert_raw(self, data: dict) -> dict:
        """Add a raw alert dict (no Pydantic validation)."""
        self.alerts.append(data)
        self.total_alert_count += 1
        if len(self.alerts) > self.MAX_HISTORY:
            self.alerts.pop(0)
        return data

    def get_recent_events(self, limit: int = 20) -> List[dict]:
        """Get recent events (both audio + vision) sorted by timestamp."""
        combined = self.audio_events + self.vision_events
        combined.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
        return combined[:limit]

    def get_recent_alerts(self, limit: int = 20) -> List[dict]:
        return self.alerts[-limit:][::-1]

    @property
    def uptime(self) -> float:
        return (datetime.now() - self.start_time).total_seconds()

