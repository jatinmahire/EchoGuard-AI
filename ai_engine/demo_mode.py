"""
EchoGuard -- Demo Mode Simulator (Phase 3.5)

Generates realistic simulated events for testing the dashboard
without requiring real hardware (camera, microphone, Mini-Omni2).

Usage:
    from ai_engine.demo_mode import DemoSimulator
    demo = DemoSimulator(ws_manager, alert_store)
    demo.start()   # begins generating events
    demo.stop()    # stops
"""

import time
import random
import asyncio
import threading
from datetime import datetime
from utils.logger import get_logger

log = get_logger("DEMO")

# ── Simulated Event Templates ────────────────────────────────────

AUDIO_EVENTS = [
    {"event": "glass_breaking",   "severity": "high",     "confidence": 0.88},
    {"event": "coughing",         "severity": "low",      "confidence": 0.92},
    {"event": "repeated_cough",   "severity": "medium",   "confidence": 0.85},
    {"event": "crying",           "severity": "medium",   "confidence": 0.78},
    {"event": "screaming",        "severity": "high",     "confidence": 0.91},
    {"event": "call_for_help",    "severity": "critical", "confidence": 0.95},
    {"event": "heavy_breathing",  "severity": "low",      "confidence": 0.70},
    {"event": "door_slam",        "severity": "low",      "confidence": 0.82},
    {"event": "alarm_beeping",    "severity": "medium",   "confidence": 0.89},
    {"event": "silence",          "severity": "low",      "confidence": 0.60},
]

VISION_EVENTS = [
    {"event": "patient_motion",     "severity": "low",      "confidence": 0.75},
    {"event": "possible_fall",      "severity": "critical", "confidence": 0.90},
    {"event": "patient_on_floor",   "severity": "critical", "confidence": 0.93},
    {"event": "standing_on_bed",    "severity": "high",     "confidence": 0.87},
    {"event": "abnormal_movement",  "severity": "medium",   "confidence": 0.80},
    {"event": "patient_sitting",    "severity": "low",      "confidence": 0.65},
    {"event": "patient_walking",    "severity": "low",      "confidence": 0.72},
    {"event": "patient_lying_down", "severity": "low",      "confidence": 0.68},
]

ALERT_SCENARIOS = [
    {
        "alert_type": "patient_fall",
        "severity": "critical",
        "confidence": 0.92,
        "source": "reasoning_engine",
        "evidence": {
            "vision_event": "possible_fall",
            "audio_event": "screaming",
            "snapshot_path": None,
            "confidence_score": 0.92,
        },
        "omni_confirmed": True,
        "explanation": "Camera detected 'possible_fall' and audio detected 'screaming' simultaneously. Confidence: 92%. Severity: CRITICAL. Mini-Omni2 AI confirmed this event is genuine.",
    },
    {
        "alert_type": "patient_distress",
        "severity": "high",
        "confidence": 0.85,
        "source": "reasoning_engine",
        "evidence": {
            "vision_event": "abnormal_movement",
            "audio_event": "crying",
            "snapshot_path": None,
            "confidence_score": 0.85,
        },
        "omni_confirmed": True,
        "explanation": "Audio detected 'crying' and camera detected 'abnormal_movement'. Confidence: 85%. Severity: HIGH. Mini-Omni2 confirmed.",
    },
    {
        "alert_type": "bed_exit",
        "severity": "high",
        "confidence": 0.88,
        "source": "reasoning_engine",
        "evidence": {
            "vision_event": "standing_on_bed",
            "audio_event": None,
            "snapshot_path": None,
            "confidence_score": 0.88,
        },
        "omni_confirmed": False,
        "explanation": "Camera detected 'standing_on_bed'. Confidence: 88%. Severity: HIGH. Alert sent for precaution.",
    },
    {
        "alert_type": "help_request",
        "severity": "critical",
        "confidence": 0.95,
        "source": "voice_assistant",
        "evidence": {
            "vision_event": None,
            "audio_event": "call_for_help",
            "snapshot_path": None,
            "confidence_score": 0.95,
        },
        "omni_confirmed": True,
        "explanation": "Audio detected 'call_for_help'. Confidence: 95%. Severity: CRITICAL. Mini-Omni2 AI confirmed this event is genuine.",
    },
    {
        "alert_type": "environmental_hazard",
        "severity": "medium",
        "confidence": 0.78,
        "source": "reasoning_engine",
        "evidence": {
            "vision_event": None,
            "audio_event": "glass_breaking",
            "snapshot_path": None,
            "confidence_score": 0.78,
        },
        "explanation": "Audio detected 'glass_breaking'. Confidence: 78%. Severity: MEDIUM.",
    },
]


class DemoSimulator:
    """
    Generates simulated audio/vision events and alerts
    at configurable intervals for dashboard testing.

    Intervals (seconds):
        audio_event:   2 - 6
        vision_event:  3 - 8
        alert:         12 - 25
        status_update: 5
    """

    def __init__(self, ws_manager, alert_store):
        self._ws = ws_manager
        self._store = alert_store
        self._running = False
        self._thread = None
        self._loop = None
        self._events_sent = 0
        self._alerts_sent = 0
        self._start_time = None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def stats(self) -> dict:
        uptime = 0
        if self._start_time:
            uptime = int(time.time() - self._start_time)
        return {
            "demo_running": self._running,
            "demo_events_sent": self._events_sent,
            "demo_alerts_sent": self._alerts_sent,
            "demo_uptime": uptime,
        }

    def start(self):
        """Start the demo simulator in a background thread."""
        if self._running:
            log.warning("[DEMO] Already running")
            return

        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        log.info("[DEMO] Demo mode STARTED — generating simulated events")

    def stop(self):
        """Stop the demo simulator."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        log.info("[DEMO] Demo mode STOPPED")

    def _run_loop(self):
        """Main loop — creates an asyncio event loop for broadcasts."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._generate_events())
        except Exception as e:
            log.error(f"[DEMO] Loop error: {e}")
        finally:
            self._loop.close()

    async def _generate_events(self):
        """Async event generator — sends audio, vision, and alert events."""
        next_audio = time.time() + random.uniform(1, 3)
        next_vision = time.time() + random.uniform(2, 4)
        next_alert = time.time() + random.uniform(8, 15)
        next_status = time.time() + 3

        while self._running:
            now = time.time()

            # Audio event
            if now >= next_audio:
                await self._send_audio_event()
                next_audio = now + random.uniform(2, 6)

            # Vision event
            if now >= next_vision:
                await self._send_vision_event()
                next_vision = now + random.uniform(3, 8)

            # Alert (less frequent)
            if now >= next_alert:
                await self._send_alert()
                next_alert = now + random.uniform(12, 25)

            # Pipeline status updates
            if now >= next_status:
                await self._send_status()
                next_status = now + 5

            await asyncio.sleep(0.5)

    async def _send_audio_event(self):
        """Send a simulated audio event."""
        template = random.choice(AUDIO_EVENTS)
        event = {
            **template,
            "confidence": round(template["confidence"] + random.uniform(-0.1, 0.05), 2),
            "timestamp": datetime.now().isoformat(),
        }
        event["confidence"] = max(0.1, min(1.0, event["confidence"]))

        entry = self._store.add_audio_event_raw(event)
        await self._ws.broadcast({"type": "audio_event", "data": entry})
        self._events_sent += 1

    async def _send_vision_event(self):
        """Send a simulated vision event."""
        template = random.choice(VISION_EVENTS)
        event = {
            **template,
            "confidence": round(template["confidence"] + random.uniform(-0.1, 0.05), 2),
            "timestamp": datetime.now().isoformat(),
        }
        event["confidence"] = max(0.1, min(1.0, event["confidence"]))

        entry = self._store.add_vision_event_raw(event)
        await self._ws.broadcast({"type": "vision_event", "data": entry})
        self._events_sent += 1

    async def _send_alert(self):
        """Send a simulated alert with evidence."""
        template = random.choice(ALERT_SCENARIOS)
        alert = {
            **template,
            "alert_id": f"demo_{int(time.time() * 1000)}",
            "confidence": round(template["confidence"] + random.uniform(-0.05, 0.05), 3),
            "timestamp": datetime.now().isoformat(),
        }
        alert["confidence"] = max(0.1, min(1.0, alert["confidence"]))

        entry = self._store.add_alert_raw(alert)
        await self._ws.broadcast({"type": "alert", "data": entry})
        self._alerts_sent += 1
        log.info(f"[DEMO] Alert: {alert['alert_type']} [{alert['severity']}]")

    async def _send_status(self):
        """Send simulated pipeline status."""
        statuses = ["running", "running", "running", "degraded"]
        await self._ws.broadcast({
            "type": "pipeline_status",
            "data": {
                "audio": random.choice(statuses),
                "vision": random.choice(statuses),
                "voice_assistant": "listening",
                "omni": "ready",
            },
        })
