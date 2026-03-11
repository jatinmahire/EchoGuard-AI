"""
EchoGuard — Event Sender
Sends detection events from the AI engine to the FastAPI backend via HTTP.
Includes retry logic, auto-timestamps, and health-check capability.

Functions:
    send_audio_event(event_type, confidence)   → POST /event/audio
    send_vision_event(event_type, confidence)   → POST /event/vision
    send_alert(alert_type, severity, confidence)→ POST /alert
    send_pipeline_status(audio, vision, engine) → POST /pipeline/status
    get_system_health()                         → GET  /health
    wait_for_server(timeout)                    → blocks until server is up
"""

import requests
import time
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config

log = get_logger("SENDER")

# ── Retry configuration ─────────────────────────────────────────
MAX_RETRIES = 3
RETRY_DELAY_SEC = 1.0
REQUEST_TIMEOUT = 5


def _send_request(endpoint: str, payload: dict, retries: int = MAX_RETRIES) -> dict | None:
    """
    Send a POST request to the backend with retry logic.

    Args:
        endpoint: API path (e.g., "/event/audio")
        payload: JSON body
        retries: number of retry attempts

    Returns:
        Response JSON dict on success, None on failure
    """
    url = f"{Config.SERVER_URL}{endpoint}"

    for attempt in range(1, retries + 1):
        try:
            response = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 503:
                log.warning(f"Server queue full for {endpoint}, retrying...")
                time.sleep(RETRY_DELAY_SEC)
            else:
                log.warning(f"Server returned {response.status_code} for {endpoint}")
                return None
        except requests.ConnectionError:
            if attempt < retries:
                log.warning(f"Connection failed ({attempt}/{retries}), retrying in {RETRY_DELAY_SEC}s...")
                time.sleep(RETRY_DELAY_SEC)
            else:
                log.error(f"Failed to reach server at {url} after {retries} attempts")
        except requests.Timeout:
            log.error(f"Request to {url} timed out (attempt {attempt}/{retries})")
            if attempt < retries:
                time.sleep(RETRY_DELAY_SEC)
        except Exception as e:
            log.error(f"Unexpected error sending to {url}: {e}")

    return None


# ══════════════════════════════════════════════════════════════════
#  EVENT SENDER FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def send_audio_event(event_type: str, confidence: float) -> bool:
    """
    Send an audio detection event to the backend.
    Severity is auto-assigned by the backend based on event type.

    Args:
        event_type:  e.g., "cough", "impact_sound", "distress_voice"
        confidence:  float 0.0 to 1.0

    Returns:
        True if sent successfully
    """
    payload = {
        "event": event_type,
        "confidence": round(confidence, 3),
        "timestamp": datetime.now().isoformat(),
    }
    log.info(f"Sending audio event: {event_type} ({confidence:.2f})")
    result = _send_request("/event/audio", payload)
    return result is not None


def send_vision_event(event_type: str, confidence: float) -> bool:
    """
    Send a vision detection event to the backend.
    Severity is auto-assigned by the backend based on event type.

    Args:
        event_type:  e.g., "possible_fall", "patient_on_floor", "standing_on_bed"
        confidence:  float 0.0 to 1.0

    Returns:
        True if sent successfully
    """
    payload = {
        "event": event_type,
        "confidence": round(confidence, 3),
        "timestamp": datetime.now().isoformat(),
    }
    log.info(f"Sending vision event: {event_type} ({confidence:.2f})")
    result = _send_request("/event/vision", payload)
    return result is not None


def send_alert(alert_type: str, severity: str = None, confidence: float = 0.9) -> bool:
    """
    Send a confirmed emergency alert to the backend.
    If severity is None, the backend auto-classifies it from SEVERITY_MAP.

    Args:
        alert_type:  e.g., "Fall Detected", "Patient Distress"
        severity:    "low", "medium", "high", "critical" (or None for auto)
        confidence:  float 0.0 to 1.0

    Returns:
        True if sent successfully
    """
    payload = {
        "alert_type": alert_type,
        "confidence": round(confidence, 3),
        "source": "decision_engine",
        "timestamp": datetime.now().isoformat(),
    }
    if severity is not None:
        payload["severity"] = severity

    log.warning(f"🚨 Sending alert: {alert_type} (severity: {severity or 'auto'})")
    result = _send_request("/alert", payload)
    return result is not None


def send_pipeline_status(
    audio: str = None, vision: str = None, decision_engine: str = None,
    voice_assistant: str = None, omni: str = None
) -> bool:
    """
    Report pipeline status to the backend. Dashboard reflects this in real-time.

    Args:
        audio: "running" | "standby" | "error"
        vision: "running" | "standby" | "error"
        decision_engine: "running" | "standby" | "error"
        voice_assistant: "listening" | "conversation" | "standby" | "error"
        omni: "ready" | "standby" | "offline" | "error"

    Returns:
        True if sent successfully
    """
    payload = {}
    if audio:
        payload["audio"] = audio
    if vision:
        payload["vision"] = vision
    if decision_engine:
        payload["decision_engine"] = decision_engine
    if voice_assistant:
        payload["voice_assistant"] = voice_assistant
    if omni:
        payload["omni"] = omni

    if not payload:
        return True

    result = _send_request("/pipeline/status", payload, retries=1)
    return result is not None


# ══════════════════════════════════════════════════════════════════
#  SYSTEM HEALTH & READINESS
# ══════════════════════════════════════════════════════════════════

def get_system_health() -> dict | None:
    """
    Fetch the full system health report from GET /health.

    Returns:
        Health dict or None if server unreachable
    """
    try:
        response = requests.get(f"{Config.SERVER_URL}/health", timeout=REQUEST_TIMEOUT)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def wait_for_server(timeout: int = 30) -> bool:
    """
    Block until the backend server is reachable or timeout expires.

    Args:
        timeout: Maximum seconds to wait

    Returns:
        True if server is up, False if timed out
    """
    start = time.time()
    log.info(f"Waiting for server at {Config.SERVER_URL} (timeout: {timeout}s)...")

    while time.time() - start < timeout:
        try:
            r = requests.get(f"{Config.SERVER_URL}/status", timeout=2)
            if r.status_code == 200:
                log.info("Server is ready!")
                return True
        except Exception:
            pass
        time.sleep(0.5)

    log.error(f"Server did not become ready within {timeout}s")
    return False
