"""
EchoGuard -- Omni Reasoning Engine (Phase 2.4)
Combines audio + vision pipeline events and uses Mini-Omni2 for
advanced multimodal reasoning to confirm or escalate alerts.

Architecture:
    CameraPipeline --+
                     +---> ReasoningEngine ---> DecisionEngine ---> Alerts
    AudioPipeline  --+          |
                          Mini-Omni2
                        (optional AI reasoning)

Features:
    - Polls audio + vision pipelines and correlates via DecisionEngine
    - Mini-Omni2 confirmation for CRITICAL/HIGH alerts
    - Reasoning cooldown to prevent GPU overload
    - Evidence snapshots saved to data/snapshots/
    - Enriched alert payloads with full evidence
"""

import os
import time
import threading
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config

log = get_logger("REASON")

# Project root for resolving snapshot paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ReasoningEngine:
    """
    Orchestrates audio + vision pipelines and Mini-Omni2 for
    intelligent alert generation with evidence collection.
    """

    POLL_INTERVAL = 0.5
    OMNI_CONFIRM_SEVERITIES = {"critical", "high"}

    def __init__(
        self,
        audio_pipeline,
        camera_pipeline,
        decision_engine,
        omni_client=None,
        event_queue=None,
    ):
        self._audio = audio_pipeline
        self._camera = camera_pipeline
        self._decision = decision_engine
        self._omni = omni_client
        self._queue = event_queue

        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        # Stats
        self._events_processed = 0
        self._alerts_generated = 0
        self._omni_queries = 0
        self._omni_skipped = 0
        self._last_alert = None

        # Recent events buffer (for correlation window)
        self._recent_audio = None
        self._recent_vision = None
        self._audio_timestamp = 0
        self._vision_timestamp = 0

        # ── Omni reasoning cooldown ──────────────────────────────
        self._last_omni_call_time = 0
        self._last_omni_result = None
        self._reasoning_cooldown = Config.OMNI_REASONING_COOLDOWN
        self._omni_requests_this_minute = 0
        self._omni_minute_start = 0

        # ── Snapshot directory ───────────────────────────────────
        self._snapshot_dir = os.path.join(PROJECT_ROOT, Config.SNAPSHOT_DIR)
        os.makedirs(self._snapshot_dir, exist_ok=True)
        self._snapshot_counter = 0

        log.info("ReasoningEngine initialized")

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start the reasoning engine polling loop."""
        if self._running:
            log.warning("ReasoningEngine already running")
            return
        self._running = True
        self._thread = threading.Thread(target=self._reasoning_loop, daemon=True)
        self._thread.start()
        log.info("ReasoningEngine started")

    def stop(self):
        """Stop the reasoning engine."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        log.info("ReasoningEngine stopped")

    # ── Main Loop ────────────────────────────────────────────────

    def _reasoning_loop(self):
        """Main reasoning loop -- polls pipelines and generates alerts."""
        try:
            while self._running:
                try:
                    audio_event = self._audio.get_latest_event() if self._audio else None
                    vision_event = self._camera.get_latest_event() if self._camera else None

                    now = time.time()
                    if audio_event:
                        self._recent_audio = audio_event
                        self._audio_timestamp = now
                        self._events_processed += 1
                    if vision_event:
                        self._recent_vision = vision_event
                        self._vision_timestamp = now
                        self._events_processed += 1

                    # Expire old events
                    window = Config.MULTI_SIGNAL_WINDOW_SEC
                    if now - self._audio_timestamp > window:
                        self._recent_audio = None
                    if now - self._vision_timestamp > window:
                        self._recent_vision = None

                    if self._recent_audio or self._recent_vision:
                        alert = self._decision.analyze(
                            self._recent_audio, self._recent_vision
                        )
                        if alert:
                            alert = self._maybe_confirm_with_omni(alert)
                            if alert:
                                alert = self._attach_evidence(alert)
                                alert = self._generate_explanation(alert)
                                self._dispatch_alert(alert)

                    time.sleep(self.POLL_INTERVAL)

                except Exception as e:
                    log.error(f"ReasoningEngine error (recoverable): {e}")
                    time.sleep(1.0)

        except Exception as fatal:
            log.error(f"ReasoningEngine CRASHED: {fatal}")

    # ── Mini-Omni2 Confirmation (with cooldown) ──────────────────

    def _maybe_confirm_with_omni(self, alert: dict) -> dict | None:
        """
        For high-severity alerts, ask Mini-Omni2 to confirm.
        Applies a cooldown to prevent GPU overload.
        """
        if self._omni is None or not self._omni.is_ready:
            return alert

        severity = str(alert.get("severity", "")).lower()
        if severity not in self.OMNI_CONFIRM_SEVERITIES:
            return alert

        # ── Cooldown check ───────────────────────────────────────
        now = time.time()
        if now - self._last_omni_call_time < self._reasoning_cooldown:
            self._omni_skipped += 1
            log.info("[REASONING] Omni call skipped due to cooldown.")
            # Reuse the last reasoning result if available
            if self._last_omni_result is not None:
                return self._apply_cached_omni_result(alert)
            return alert

        # ── Per-minute rate limit check ──────────────────────────
        if now - self._omni_minute_start > 60:
            self._omni_requests_this_minute = 0
            self._omni_minute_start = now
        if self._omni_requests_this_minute >= Config.OMNI_MAX_REQUESTS_PER_MIN:
            self._omni_skipped += 1
            log.info("[REASONING] Omni call skipped (rate limit).")
            if self._last_omni_result is not None:
                return self._apply_cached_omni_result(alert)
            return alert

        try:
            # Take a camera snapshot
            snapshot_path = self._save_evidence_snapshot()

            prompt = self._build_confirmation_prompt(alert)
            log.info(f"[REASON] Consulting Mini-Omni2 for: {alert.get('alert_type')}")

            self._last_omni_call_time = time.time()
            self._omni_queries += 1
            self._omni_requests_this_minute += 1

            result = self._omni.send_reasoning_prompt(
                text=prompt, image_path=snapshot_path,
            )

            if result is None:
                return alert

            # Cache the result for cooldown reuse
            self._last_omni_result = result

            return self._apply_omni_result(alert, result, severity)

        except Exception as e:
            log.error(f"[REASON] Omni confirmation failed: {e}")
            return alert

    def _apply_omni_result(self, alert: dict, result: dict, severity: str) -> dict | None:
        """Apply Mini-Omni2 result to the alert."""
        omni_alert = result.get("alert", False)
        omni_confidence = result.get("confidence", 0)
        omni_type = result.get("type", "unknown")

        if omni_alert:
            original_conf = alert.get("confidence", 0.5)
            boosted = min(0.99, (original_conf + omni_confidence) / 2 + 0.1)
            alert["confidence"] = round(boosted, 2)
            alert["omni_confirmed"] = True
            alert["omni_type"] = omni_type
            alert["omni_raw"] = result.get("raw_text", "")[:200]
            log.info(
                f"[REASON] Mini-Omni2 CONFIRMS: {alert['alert_type']} "
                f"(boosted confidence: {alert['confidence']})"
            )
        else:
            if severity == "critical":
                alert["omni_confirmed"] = False
                alert["omni_note"] = "Mini-Omni2 did not confirm this event"
                log.warning(
                    f"[REASON] Mini-Omni2 did NOT confirm critical alert: "
                    f"{alert['alert_type']} -- sending anyway"
                )
            else:
                log.info(
                    f"[REASON] Mini-Omni2 suppressed false positive: "
                    f"{alert['alert_type']}"
                )
                return None

        return alert

    def _apply_cached_omni_result(self, alert: dict) -> dict | None:
        """Apply a cached Mini-Omni2 result during cooldown."""
        severity = str(alert.get("severity", "")).lower()
        return self._apply_omni_result(alert, self._last_omni_result, severity)

    # ── Evidence Collection ──────────────────────────────────────

    def _save_evidence_snapshot(self) -> str | None:
        """
        Save a camera snapshot to data/snapshots/ for evidence.
        Returns the relative path, or None on failure.
        """
        if not self._camera:
            return None

        try:
            self._snapshot_counter += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"frame_{timestamp}_{self._snapshot_counter:04d}.jpg"
            full_path = os.path.join(self._snapshot_dir, filename)

            if self._camera.save_snapshot(full_path):
                log.info(f"[REASON] Snapshot saved: {filename}")
                return full_path
        except Exception as e:
            log.warning(f"[REASON] Failed to save snapshot: {e}")

        return None

    def _attach_evidence(self, alert: dict) -> dict:
        """
        Attach supporting evidence data to the alert payload.

        Enriched format:
        {
            "alert_type": "...",
            "severity": "...",
            "confidence": 0.92,
            "evidence": {
                "vision_event": {...},
                "audio_event": {...},
                "snapshot_path": "data/snapshots/frame_001.jpg",
                "confidence_score": 0.92
            }
        }
        """
        # Save a fresh snapshot for evidence
        snapshot_path = self._save_evidence_snapshot()

        # Build relative path for the dashboard
        relative_snapshot = None
        if snapshot_path:
            try:
                relative_snapshot = os.path.relpath(snapshot_path, PROJECT_ROOT)
            except ValueError:
                relative_snapshot = snapshot_path

        alert["evidence"] = {
            "vision_event": self._recent_vision,
            "audio_event": self._recent_audio,
            "snapshot_path": relative_snapshot,
            "confidence_score": alert.get("confidence", 0),
        }

        return alert

    def _generate_explanation(self, alert: dict) -> dict:
        """
        Generate a concise, human-readable explanation for the alert.

        Combines the alert type, severity, evidence, and Omni confirmation
        into a sentence that explains WHY the alert was triggered.
        """
        alert_type = alert.get("alert_type", "Unknown")
        severity = alert.get("severity", "unknown")
        confidence = alert.get("confidence", 0)
        evidence = alert.get("evidence", {})
        omni_confirmed = alert.get("omni_confirmed")

        # ── Build explanation parts ─────────────────────────────
        parts = []

        # 1. What was detected?
        audio_ev = evidence.get("audio_event")
        vision_ev = evidence.get("vision_event")

        if audio_ev and vision_ev:
            audio_label = self._event_label(audio_ev)
            vision_label = self._event_label(vision_ev)
            parts.append(
                f"Audio detected '{audio_label}' and camera detected "
                f"'{vision_label}' simultaneously."
            )
        elif audio_ev:
            parts.append(f"Audio detected '{self._event_label(audio_ev)}'.")
        elif vision_ev:
            parts.append(f"Camera detected '{self._event_label(vision_ev)}'.")
        else:
            parts.append(f"An event of type '{alert_type}' was detected.")

        # 2. Confidence & severity
        conf_pct = round(confidence * 100)
        parts.append(
            f"Confidence: {conf_pct}%. Severity: {severity.upper()}."
        )

        # 3. Omni confirmation
        if omni_confirmed is True:
            parts.append(
                "Mini-Omni2 AI confirmed this event is genuine."
            )
        elif omni_confirmed is False:
            parts.append(
                "Mini-Omni2 AI did not confirm this event. "
                "Alert sent for precaution."
            )

        # 4. Snapshot
        snapshot = evidence.get("snapshot_path")
        if snapshot:
            parts.append("A camera snapshot was saved as evidence.")

        explanation = " ".join(parts)

        # Truncate to keep dashboard display concise
        MAX_EXPLANATION_LENGTH = 250
        if len(explanation) > MAX_EXPLANATION_LENGTH:
            # Cut at last sentence boundary before limit
            truncated = explanation[:MAX_EXPLANATION_LENGTH]
            last_period = truncated.rfind(".")
            if last_period > 50:
                explanation = truncated[: last_period + 1]
            else:
                # Fallback: cut at last space
                last_space = truncated.rfind(" ")
                explanation = truncated[:last_space] + "..."

        alert["explanation"] = explanation
        return alert

    @staticmethod
    def _event_label(event) -> str:
        """Extract a human-readable label from an event object or string."""
        if isinstance(event, dict):
            return event.get("event", event.get("type", str(event)))
        return str(event)

    # ── Alert Dispatch ───────────────────────────────────────────

    def _build_confirmation_prompt(self, alert: dict) -> str:
        """Build a text prompt for Mini-Omni2 confirmation."""
        alert_type = alert.get("alert_type", "Unknown")
        severity = alert.get("severity", "unknown")
        confidence = alert.get("confidence", 0)
        source = alert.get("source", "unknown")
        audio_event = alert.get("audio_event", "none")
        vision_event = alert.get("vision_event", "none")

        prompt = (
            f"EchoGuard alert confirmation request.\n"
            f"Alert: {alert_type}\n"
            f"Severity: {severity}\n"
            f"Confidence: {confidence}\n"
            f"Source: {source}\n"
            f"Audio detection: {audio_event}\n"
            f"Vision detection: {vision_event}\n\n"
            f"Look at the camera image. Is the patient actually in danger? "
            f"Respond with a JSON object: "
            f'{{"alert": true/false, "type": "event_type", '
            f'"severity": "CRITICAL/HIGH/MEDIUM/LOW", "confidence": 0.0-1.0}}'
        )
        return prompt

    def _dispatch_alert(self, alert: dict):
        """Send a confirmed alert with evidence to the event queue."""
        self._alerts_generated += 1
        self._last_alert = alert

        log.warning(
            f"ALERT #{self._alerts_generated}: {alert['alert_type']} "
            f"[{alert['severity']}] confidence={alert['confidence']} "
            f"source={alert.get('source', 'unknown')}"
        )

        if self._queue:
            try:
                self._queue.enqueue({
                    "type": "alert",
                    "data": alert,
                    "timestamp": datetime.now().isoformat(),
                })
            except Exception as e:
                log.error(f"Failed to enqueue alert: {e}")

        self._recent_audio = None
        self._recent_vision = None

    # ── State Access ─────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def events_processed(self) -> int:
        return self._events_processed

    @property
    def alerts_generated(self) -> int:
        return self._alerts_generated

    @property
    def omni_queries(self) -> int:
        return self._omni_queries

    @property
    def omni_skipped(self) -> int:
        """Number of Omni calls skipped due to cooldown."""
        return self._omni_skipped

    @property
    def last_alert(self) -> dict | None:
        return self._last_alert

    @property
    def status(self) -> str:
        return "running" if self._running else "standby"

    @property
    def stats(self) -> dict:
        """Return engine stats for health/debug endpoints."""
        return {
            "status": self.status,
            "events_processed": self._events_processed,
            "alerts_generated": self._alerts_generated,
            "omni_queries": self._omni_queries,
            "omni_skipped": self._omni_skipped,
            "last_alert_type": (
                self._last_alert.get("alert_type") if self._last_alert else None
            ),
        }
