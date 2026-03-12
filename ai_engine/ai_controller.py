"""
EchoGuard -- Central AI Controller (Phase 3.1)
Orchestrates all AI modules and bridges them to the FastAPI backend.

Manages the lifecycle of:
    - CameraPipeline  (vision detection)
    - AudioPipeline   (sound classification)
    - ReasoningEngine  (multi-signal fusion + Mini-Omni2)
    - VoiceAssistant   (wake-word interaction)
    - PipelineSupervisor (auto-restart on crash)

Events flow:  Pipelines -> ReasoningEngine -> event_sender -> Backend
"""

import time
import threading
from utils.logger import get_logger
from utils.config import Config
from utils.event_sender import (
    send_audio_event,
    send_vision_event,
    send_alert,
    send_pipeline_status,
    wait_for_server,
)
from ai_engine.audio_pipeline import AudioPipeline
from ai_engine.camera_pipeline import CameraPipeline
from ai_engine.decision_engine import DecisionEngine
from ai_engine.reasoning_engine import ReasoningEngine
from ai_engine.voice_assistant import VoiceAssistant
from ai_engine.omni_client import OmniClient
from ai_engine.bedside_monitor import BedsideMonitor

log = get_logger("AI")


class PipelineSupervisor:
    """
    Monitors pipeline health and auto-restarts crashed pipelines.
    Checks every `check_interval` seconds, limits to `max_restarts`.
    """

    def __init__(self, pipelines: dict, check_interval=2.0, cooldown=5.0, max_restarts=5):
        self._pipelines = pipelines  # {"audio": pipeline, "vision": pipeline}
        self.check_interval = check_interval
        self.cooldown = cooldown
        self.max_restarts = max_restarts
        self._running = False
        self._thread = None
        self._log = get_logger("SUPERVISOR")

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        self._log.info(
            f"Pipeline supervisor started "
            f"(check={self.check_interval}s, cooldown={self.cooldown}s, "
            f"max_restarts={self.max_restarts})"
        )

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._log.info("Pipeline supervisor stopped")

    def _monitor_loop(self):
        while self._running:
            try:
                for name, pipeline in self._pipelines.items():
                    self._check_and_recover(name, pipeline)
            except Exception as e:
                self._log.error(f"Supervisor error: {e}")
            time.sleep(self.check_interval)

    def _check_and_recover(self, name: str, pipeline):
        if not pipeline.has_crashed:
            return

        error_msg = pipeline.last_error or "unknown error"
        restart_num = pipeline.restart_count + 1

        if pipeline.restart_count >= self.max_restarts:
            self._log.error(
                f"{name} pipeline exceeded max restarts ({self.max_restarts}). "
                f"Last error: {error_msg}"
            )
            send_pipeline_status(**{name: "error"})
            return

        self._log.warning(
            f"{name} pipeline crashed: {error_msg} -- "
            f"restarting in {self.cooldown}s (attempt {restart_num}/{self.max_restarts})"
        )
        send_pipeline_status(**{name: "error"})
        time.sleep(self.cooldown)

        try:
            pipeline.reset()
            pipeline.start()
            self._log.info(f"{name} pipeline restarted (attempt {restart_num})")
            send_pipeline_status(**{name: "running"})
        except Exception as e:
            self._log.error(f"Failed to restart {name} pipeline: {e}")
            send_pipeline_status(**{name: "error"})

    @property
    def recovery_stats(self) -> dict:
        stats = {}
        for name, pipeline in self._pipelines.items():
            stats[f"{name}_restart_count"] = pipeline.restart_count
            stats[f"{name}_last_error"] = pipeline.last_error
        # Camera reconnect
        vision = self._pipelines.get("vision")
        if vision and hasattr(vision, "reconnect_count"):
            stats["camera_reconnect_count"] = vision.reconnect_count
        # Audio reconnect
        audio = self._pipelines.get("audio")
        if audio and hasattr(audio, "reconnect_count"):
            stats["audio_reconnect_count"] = audio.reconnect_count
        return stats


class AIController:
    """
    Central AI controller that manages all AI modules and bridges
    them to the FastAPI backend.

    Usage:
        controller = AIController()
        controller.start()   # starts everything
        ...
        controller.stop()    # graceful shutdown
    """

    def __init__(self):
        # ── Initialize all AI modules ────────────────────────────
        self.audio_pipeline = AudioPipeline()
        self.camera_pipeline = CameraPipeline()
        self.decision_engine = DecisionEngine()
        self.omni_client = OmniClient()
        self.voice_assistant = VoiceAssistant(
            omni_client=self.omni_client, event_queue=None
        )
        self.reasoning_engine = ReasoningEngine(
            audio_pipeline=self.audio_pipeline,
            camera_pipeline=self.camera_pipeline,
            decision_engine=self.decision_engine,
            omni_client=self.omni_client,
            event_queue=None,  # We handle dispatch ourselves
        )

        # ── Supervisor ───────────────────────────────────────────
        self.supervisor = PipelineSupervisor(
            pipelines={
                "audio": self.audio_pipeline,
                "vision": self.camera_pipeline,
                "voice_assistant": self.voice_assistant,
            },
            check_interval=2.0,
            cooldown=5.0,
            max_restarts=5,
        )

        # ── Alert forwarding thread ──────────────────────────────
        self._forwarder_running = False
        self._forwarder_thread = None

        # ── Status reporter thread ───────────────────────────────
        self._status_reporter_thread = None
        # ── Debug mode thread ───────────────────────────────────────
        self._debug_thread = None
        # ── Bedside Monitor ──────────────────────────────────────
        self.bedside_monitor = BedsideMonitor(
            camera_pipeline=self.camera_pipeline,
            audio_pipeline=self.audio_pipeline,
            voice_assistant=self.voice_assistant,
            reasoning_engine=self.reasoning_engine,
        )

        log.info("AIController initialized -- all modules created")

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start all AI modules and connect them to the backend."""
        log.info("[AI] Starting AI system...")

        # 1. Start pipelines
        self.camera_pipeline.start()
        log.info("[AI] Camera pipeline started")

        self.audio_pipeline.start()
        log.info("[AI] Audio pipeline started")

        # 2. Start reasoning engine (polls pipelines internally)
        self.reasoning_engine.start()
        log.info("[AI] Reasoning engine active")

        # 3. Start voice assistant
        self.voice_assistant.start()
        log.info("[AI] Voice assistant started")

        # 4. Start supervisor
        self.supervisor.start()

        # 5. Start alert forwarder (bridges reasoning engine -> backend)
        self._start_alert_forwarder()

        # 6. Report initial status to backend (with delay so pipelines can init)
        self._start_status_reporter()

        # 7. Start Mini-Omni2 server
        log.info("[AI] Starting Mini-Omni2 model server (CPU mode)...")
        if self.omni_client.start_server():
            log.info("[AI] Mini-Omni2 server process launched")
            log.info("[AI] Waiting for Mini-Omni2 model to load (this may take a few minutes on CPU)...")
            if self.omni_client.wait_until_ready():
                log.info("[AI] Mini-Omni2 model is ready!")
            else:
                log.warning("[AI] Mini-Omni2 did not become ready in time — system continues without it")
        else:
            log.warning("[AI] Mini-Omni2 server failed to start — system continues without it")

        # 8. Start Omni watchdog (pings Mini-Omni2 every 10s)
        self.omni_client.start_watchdog()

        # 9. Start debug mode status printer
        if Config.DEBUG_MODE:
            self._start_debug_printer()

        # 9. Bedside monitor (OpenCV window — disabled by default)
        # The dashboard at http://localhost:8000 is the primary monitor.
        # To enable the OpenCV bedside window, uncomment the line below:
        # self.bedside_monitor.start()
        log.info("[AI] Bedside monitor available (start via API if needed)")

        log.info("[AI] All AI modules running")

    def stop(self):
        """
        Gracefully shut down all AI modules in the correct order.

        Order:
            1. Alert forwarder (stop polling)
            2. Voice assistant (stop listening)
            3. Reasoning engine (stop analysis)
            4. Supervisor (stop monitoring)
            5. Audio pipeline (release microphone)
            6. Camera pipeline (release webcam via VideoCapture.release)
            7. Mini-Omni2 server (kill subprocess)
            8. Report final status to backend
        """
        log.info("[AI] Initiating graceful shutdown...")

        # 1. Stop bedside monitor first (closes OpenCV window)
        log.info("[AI] Stopping bedside monitor")
        try:
            self.bedside_monitor.stop()
        except Exception as e:
            log.warning(f"[AI] Bedside monitor stop error: {e}")

        # 2. Stop alert forwarder (prevent new backend sends)
        log.info("[AI] Stopping alert forwarder")
        self._forwarder_running = False
        if self._forwarder_thread:
            self._forwarder_thread.join(timeout=5)
            self._forwarder_thread = None

        # 2. Stop voice assistant (releases mic listener)
        log.info("[AI] Shutting down voice assistant")
        try:
            self.voice_assistant.stop()
        except Exception as e:
            log.warning(f"[AI] Voice assistant stop error: {e}")

        # 3. Stop reasoning engine (stops analysis loop)
        log.info("[AI] Stopping reasoning engine")
        try:
            self.reasoning_engine.stop()
        except Exception as e:
            log.warning(f"[AI] Reasoning engine stop error: {e}")

        # 4. Stop supervisor (stop auto-restart monitoring)
        log.info("[AI] Stopping pipeline supervisor")
        try:
            self.supervisor.stop()
        except Exception as e:
            log.warning(f"[AI] Supervisor stop error: {e}")

        # 5. Stop audio pipeline (releases sounddevice stream)
        log.info("[AI] Stopping audio pipeline")
        try:
            self.audio_pipeline.stop()
        except Exception as e:
            log.warning(f"[AI] Audio pipeline stop error: {e}")

        # 6. Stop camera pipeline (releases OpenCV VideoCapture)
        log.info("[AI] Releasing camera")
        try:
            self.camera_pipeline.stop()
        except Exception as e:
            log.warning(f"[AI] Camera pipeline stop error: {e}")

        # 7. Stop Mini-Omni2 server if running
        log.info("[AI] Stopping Mini-Omni2 server")
        try:
            self.omni_client.stop_server()
        except Exception as e:
            log.warning(f"[AI] Omni server stop error: {e}")

        # 8. Report final standby status to backend
        try:
            send_pipeline_status(
                audio="standby", vision="standby", decision_engine="standby",
                voice_assistant="standby", omni="standby"
            )
        except Exception:
            pass  # Backend may already be down

        log.info("[AI] AI controller shutdown complete")

    # ── Alert Forwarding ─────────────────────────────────────────

    def _start_alert_forwarder(self):
        """
        Start a background thread that captures alerts from the
        reasoning engine and forwards them to the backend via HTTP.
        """
        self._forwarder_running = True
        self._forwarder_thread = threading.Thread(
            target=self._alert_forwarder_loop, daemon=True
        )
        self._forwarder_thread.start()
        log.info("[AI] Alert forwarder started")

    def _alert_forwarder_loop(self):
        """
        Poll the reasoning engine for new alerts and send them to
        the backend using event_sender functions.
        """
        last_alert_id = 0

        while self._forwarder_running:
            try:
                # Check reasoning engine for new alerts
                current_count = self.reasoning_engine.alerts_generated
                if current_count > last_alert_id:
                    alert = self.reasoning_engine.last_alert
                    if alert:
                        self._forward_alert(alert)
                        # Push to bedside monitor for emergency flash
                        self.bedside_monitor.push_alert(alert)
                    last_alert_id = current_count

                # Also forward raw audio/vision events to backend
                # (reasoning engine already consumed them, but we
                #  also want the dashboard to show individual events)
                # This is handled by the reasoning engine's poll cycle.

                time.sleep(0.5)

            except Exception as e:
                log.error(f"Alert forwarder error: {e}")
                time.sleep(1.0)

    def _forward_alert(self, alert: dict):
        """Send a reasoning engine alert to the backend."""
        try:
            alert_type = alert.get("alert_type", "Unknown Alert")
            severity = alert.get("severity", "medium")
            confidence = alert.get("confidence", 0.5)

            # Build enriched payload
            payload = {
                "alert_type": alert_type,
                "severity": severity,
                "confidence": round(confidence, 3),
                "source": alert.get("source", "reasoning_engine"),
                "timestamp": alert.get("timestamp", ""),
            }

            # Add evidence if present
            evidence = alert.get("evidence")
            if evidence:
                payload["evidence"] = {
                    "snapshot_path": evidence.get("snapshot_path"),
                    "audio_event": str(evidence.get("audio_event", "")),
                    "vision_event": str(evidence.get("vision_event", "")),
                    "confidence_score": evidence.get("confidence_score", 0),
                }

            # Add Omni confirmation info
            if "omni_confirmed" in alert:
                payload["omni_confirmed"] = alert["omni_confirmed"]
            if "explanation" in alert:
                payload["explanation"] = alert["explanation"]

            send_alert(
                alert_type=alert_type,
                severity=severity,
                confidence=confidence,
            )

            log.info(f"[AI] Alert forwarded to backend: {alert_type}")

        except Exception as e:
            log.error(f"Failed to forward alert: {e}")

    def _start_status_reporter(self):
        """Start a background thread that periodically reports pipeline status."""
        self._status_reporter_thread = threading.Thread(
            target=self._status_reporter_loop, daemon=True
        )
        self._status_reporter_thread.start()

    def _status_reporter_loop(self):
        """Report pipeline status periodically so dashboard stays in sync."""
        # Initial delay so pipelines have time to initialize
        time.sleep(3)
        for _ in range(10):  # Report frequently for first 30 seconds
            if not self._forwarder_running:
                break
            self._report_status()
            time.sleep(3)
        # Then report every 15 seconds
        while self._forwarder_running:
            self._report_status()
            time.sleep(15)

    def _report_status(self):
        """Report current pipeline status to the backend."""
        # Determine omni status
        omni_stats = self.omni_client.recovery_stats
        omni_status = omni_stats.get("omni_server_status", "offline")
        if omni_status == "running":
            omni_status = "ready"

        send_pipeline_status(
            audio=self.audio_pipeline.status,
            vision=self.camera_pipeline.status,
            decision_engine=self.decision_engine.status,
            voice_assistant=self.voice_assistant.status,
            omni=omni_status,
        )

    # ── State Access ─────────────────────────────────────────────

    @property
    def recovery_stats(self) -> dict:
        """Recovery stats for the health endpoint."""
        stats = self.supervisor.recovery_stats
        # Add Omni stats
        omni_stats = self.omni_client.recovery_stats
        stats.update(omni_stats)
        return stats

    @property
    def omni_recovery(self) -> dict:
        """Mini-Omni2 recovery stats for the health endpoint."""
        return self.omni_client.recovery_stats

    @property
    def stats(self) -> dict:
        """Full system stats for monitoring."""
        return {
            "audio": self.audio_pipeline.status,
            "vision": self.camera_pipeline.status,
            "reasoning": self.reasoning_engine.status,
            "voice_assistant": self.voice_assistant.status,
            "omni": self.omni_client.recovery_stats.get("omni_server_status", "stopped"),
            "alerts_generated": self.reasoning_engine.alerts_generated,
            "events_processed": self.reasoning_engine.events_processed,
        }

    # ── Debug Mode ──────────────────────────────────────────────

    def _start_debug_printer(self):
        """Start the background debug status printer."""
        self._debug_thread = threading.Thread(
            target=self._debug_printer_loop, daemon=True
        )
        self._debug_thread.start()
        log.info("[DEBUG] Live status printer started")

    def _debug_printer_loop(self):
        """Print live system status to console periodically."""
        time.sleep(5)  # Let pipelines initialize first
        while self._forwarder_running:
            try:
                cam_status = self.camera_pipeline.status.upper()
                mic_status = "ACTIVE" if self.audio_pipeline.mic_available else "UNAVAILABLE"
                audio_status = self.audio_pipeline.status.upper()
                vision_status = self.camera_pipeline.status.upper()
                omni_status = self.omni_client.status.upper()
                reason_status = self.reasoning_engine.status.upper()
                voice_status = self.voice_assistant.status.upper()

                # Hardware verification
                if self.camera_pipeline.is_running:
                    log.info("CAMERA: frame capture active")
                if self.audio_pipeline.mic_available:
                    log.info("MIC: audio stream active")

                # GPU check
                gpu_info = self.omni_client.check_gpu_runtime()

                status_block = (
                    f"\n"
                    f"    +---------- EchoGuard Live Status ----------+\n"
                    f"    | Camera:           {cam_status:<20}|\n"
                    f"    | Mic:              {mic_status:<20}|\n"
                    f"    | Audio Events:     {audio_status:<20}|\n"
                    f"    | Vision Events:    {vision_status:<20}|\n"
                    f"    | Omni Model:       {omni_status:<20}|\n"
                    f"    | Reasoning Engine: {reason_status:<20}|\n"
                    f"    | Voice Assistant:  {voice_status:<20}|\n"
                    f"    | GPU:              {'YES' if gpu_info['gpu_available'] else 'NO':<20}|\n"
                    f"    | Device:           {gpu_info['device']:<20}|\n"
                    f"    +-------------------------------------------+"
                )
                log.info(status_block)

            except Exception as e:
                log.error(f"[DEBUG] Status printer error: {e}")

            time.sleep(Config.DEBUG_STATUS_INTERVAL)
