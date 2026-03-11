"""
EchoGuard — Bedside AI Monitor

Displays a live camera feed with AI detection overlays in an OpenCV window.
Runs in a separate thread so it never blocks the AI pipelines.

Overlay information:
    - Camera / Audio / Voice status (top-left)
    - Latest detected event (bottom area)
    - Motion bounding boxes (green rectangles)
    - EMERGENCY flash on CRITICAL alerts (red text)

Controls:
    q — close the monitor safely
"""

import cv2
import numpy as np
import threading
import time
from utils.logger import get_logger

log = get_logger("BEDSIDE")

# ── Overlay configuration ────────────────────────────────────────
WINDOW_NAME = "EchoGuard Bedside AI Monitor"
TARGET_FPS = 20
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SMALL = cv2.FONT_HERSHEY_DUPLEX

# Colors (BGR)
GREEN = (0, 220, 80)
RED = (0, 0, 255)
ORANGE = (0, 140, 255)
CYAN = (220, 200, 0)
WHITE = (255, 255, 255)
DARK_BG = (30, 30, 30)
YELLOW = (0, 255, 255)


class BedsideMonitor:
    """
    OpenCV-based bedside display showing the live camera feed
    with AI detection overlays.

    Receives data from:
        - CameraPipeline  (frames + contours)
        - AudioPipeline   (status + latest event)
        - VoiceAssistant  (status)
        - ReasoningEngine (latest alert)

    Runs in its own thread at ~20 FPS.
    """

    def __init__(self, camera_pipeline, audio_pipeline, voice_assistant, reasoning_engine):
        self._camera = camera_pipeline
        self._audio = audio_pipeline
        self._voice = voice_assistant
        self._reasoning = reasoning_engine

        self._running = False
        self._thread = None

        # Shared state from other modules
        self._latest_vision_event = None
        self._latest_audio_event = None
        self._latest_alert = None
        self._emergency_until = 0.0  # timestamp until which red flash shows

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start the monitor in a background thread."""
        if self._running:
            log.warning("[BEDSIDE] Already running")
            return

        self._running = True
        self._thread = threading.Thread(target=self._display_loop, daemon=True)
        self._thread.start()
        log.info("[BEDSIDE] Bedside monitor started")

    def stop(self):
        """Stop the monitor and close the window."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        try:
            cv2.destroyWindow(WINDOW_NAME)
        except Exception:
            pass
        log.info("[BEDSIDE] Bedside monitor stopped")

    # ── External event push (called by AIController) ─────────────

    def push_vision_event(self, event: dict):
        """Receive the latest vision event from the camera pipeline."""
        self._latest_vision_event = event

    def push_audio_event(self, event: dict):
        """Receive the latest audio event from the audio pipeline."""
        self._latest_audio_event = event

    def push_alert(self, alert: dict):
        """
        Receive a confirmed alert from the reasoning engine.
        CRITICAL alerts trigger the emergency flash.
        """
        self._latest_alert = alert
        severity = str(alert.get("severity", "")).lower()
        if severity == "critical":
            self._emergency_until = time.time() + 3.0  # flash for 3 seconds

    # ── Main Display Loop ────────────────────────────────────────

    def _display_loop(self):
        """Main rendering loop at ~20 FPS."""
        frame_interval = 1.0 / TARGET_FPS

        # Wait for camera to produce its first frame
        log.info("[BEDSIDE] Waiting for first camera frame...")
        for _ in range(100):  # 5 seconds max
            if self._camera._latest_frame is not None:
                break
            time.sleep(0.05)

        while self._running:
            try:
                loop_start = time.time()

                # 1. Get latest frame
                frame = self._camera._latest_frame
                if frame is None:
                    # Show a black placeholder
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(
                        frame, "Waiting for camera...",
                        (150, 240), FONT, 0.9, ORANGE, 2,
                    )
                else:
                    frame = frame.copy()  # Don't modify the pipeline's frame

                # 2. Draw motion bounding boxes
                self._draw_contours(frame)

                # 3. Draw status overlay (top-left)
                self._draw_status_overlay(frame)

                # 4. Draw latest event (bottom area)
                self._draw_latest_event(frame)

                # 5. Emergency flash
                self._draw_emergency(frame)

                # 6. Draw EchoGuard title bar
                self._draw_title_bar(frame)

                # 7. Audio dB level bar (right side)
                self._draw_audio_bar(frame)

                # 8. Bed zone guide lines
                self._draw_bed_zones(frame)

                # Show the frame
                cv2.imshow(WINDOW_NAME, frame)

                # Handle 'q' to quit OR window closed by user
                key = cv2.waitKey(1) & 0xFF
                window_closed = False
                try:
                    # Check if window was closed via X button
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        window_closed = True
                except Exception:
                    window_closed = True

                if key == ord("q") or window_closed:
                    log.info("[BEDSIDE] Monitor window closed — AI continues running")
                    self._running = False
                    break

                # Maintain target FPS
                elapsed = time.time() - loop_start
                sleep_time = max(0, frame_interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)

            except Exception as e:
                log.error(f"[BEDSIDE] Display error: {e}")
                time.sleep(0.5)

        try:
            cv2.destroyWindow(WINDOW_NAME)
        except Exception:
            pass
        log.info("[BEDSIDE] Monitor stopped — system continues running")

    # ── Drawing helpers ──────────────────────────────────────────

    def _draw_title_bar(self, frame):
        """Draw EchoGuard title bar at the top."""
        h, w = frame.shape[:2]
        # Semi-transparent dark bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 32), DARK_BG, -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        cv2.putText(
            frame, "EchoGuard Bedside AI Monitor",
            (10, 22), FONT, 0.55, CYAN, 1,
        )

        # Timestamp
        ts = time.strftime("%H:%M:%S")
        cv2.putText(
            frame, ts,
            (w - 90, 22), FONT_SMALL, 0.45, WHITE, 1,
        )

    def _draw_status_overlay(self, frame):
        """Draw Camera / Audio / Voice status indicators (top-left)."""
        y_start = 52
        line_height = 26

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 38), (310, 38 + 3 * line_height + 12), DARK_BG, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Camera status
        cam_status = self._camera.status.upper() if hasattr(self._camera, "status") else "UNKNOWN"
        cam_color = GREEN if cam_status == "RUNNING" else ORANGE
        cv2.putText(
            frame, f"Camera: {cam_status}",
            (12, y_start), FONT, 0.5, cam_color, 1,
        )

        # Audio status
        audio_status = self._audio.status.upper() if hasattr(self._audio, "status") else "UNKNOWN"
        audio_color = GREEN if audio_status in ("RUNNING", "LISTENING") else ORANGE
        cv2.putText(
            frame, f"Audio Detection: {audio_status}",
            (12, y_start + line_height), FONT, 0.5, audio_color, 1,
        )

        # Voice assistant status
        voice_status = self._voice.status.upper() if hasattr(self._voice, "status") else "UNKNOWN"
        voice_color = GREEN if voice_status in ("LISTENING", "PASSIVE") else ORANGE
        cv2.putText(
            frame, f"Voice Assistant: {voice_status}",
            (12, y_start + 2 * line_height), FONT, 0.5, voice_color, 1,
        )

    def _draw_contours(self, frame):
        """Draw green bounding boxes around detected motion contours."""
        contours = self._camera._latest_contours
        if not contours:
            return

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
            # Label
            area = cv2.contourArea(cnt)
            cv2.putText(
                frame, f"Motion ({area:.0f})",
                (x, y - 6), FONT, 0.4, GREEN, 1,
            )

    def _draw_latest_event(self, frame):
        """Draw the latest detected event in the bottom area."""
        h, w = frame.shape[:2]

        # Determine which event to show
        event = self._latest_vision_event or self._latest_audio_event
        if not event:
            return

        event_name = event.get("event", "unknown")
        confidence = event.get("confidence", 0)
        source = event.get("type", "event")

        # Semi-transparent bar at bottom
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 60), (w, h), DARK_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        label = f"Last Event: {event_name} detected"
        conf_text = f"Confidence: {confidence * 100:.0f}%  |  Source: {source}"

        cv2.putText(frame, label, (12, h - 35), FONT, 0.55, YELLOW, 1)
        cv2.putText(frame, conf_text, (12, h - 12), FONT, 0.4, WHITE, 1)

    def _draw_emergency(self, frame):
        """Flash red EMERGENCY text for CRITICAL alerts."""
        if time.time() > self._emergency_until:
            return

        h, w = frame.shape[:2]

        # Flash effect (toggle visibility every 0.3s)
        if int(time.time() * 3) % 2 == 0:
            # Red overlay tint
            red_overlay = frame.copy()
            cv2.rectangle(red_overlay, (0, 0), (w, h), (0, 0, 60), -1)
            cv2.addWeighted(red_overlay, 0.4, frame, 0.6, 0, frame)

            # Large text
            text = "EMERGENCY DETECTED"
            text_size = cv2.getTextSize(text, FONT, 1.4, 3)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h // 2

            # Black outline + red text
            cv2.putText(frame, text, (text_x, text_y), FONT, 1.4, (0, 0, 0), 5)
            cv2.putText(frame, text, (text_x, text_y), FONT, 1.4, RED, 3)

            # Alert type
            if self._latest_alert:
                alert_type = self._latest_alert.get("alert_type", "")
                type_size = cv2.getTextSize(alert_type, FONT, 0.7, 2)[0]
                type_x = (w - type_size[0]) // 2
                cv2.putText(
                    frame, alert_type, (type_x, text_y + 40),
                    FONT, 0.7, ORANGE, 2,
                )

    def _draw_audio_bar(self, frame):
        """Draw a vertical dB level bar on the right side of the frame."""
        h, w = frame.shape[:2]

        # Get current dB from audio pipeline
        try:
            db_level = getattr(self._audio, '_latest_decibel', 0) or 0
        except Exception:
            db_level = 0

        # Normalize dB to 0-1 range (0 dB = silence, 100 dB = very loud)
        bar_ratio = max(0.0, min(1.0, db_level / 100.0))
        bar_height = int(bar_ratio * (h - 120))

        # Bar position (right side)
        bar_x = w - 35
        bar_top = 60
        bar_bottom = h - 60

        # Background bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (bar_x - 5, bar_top), (bar_x + 15, bar_bottom), DARK_BG, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Colored bar (green→yellow→red based on level)
        if db_level > 70:
            bar_color = RED
        elif db_level > 50:
            bar_color = ORANGE
        else:
            bar_color = GREEN

        filled_top = bar_bottom - bar_height
        cv2.rectangle(frame, (bar_x, filled_top), (bar_x + 10, bar_bottom), bar_color, -1)

        # dB label
        cv2.putText(frame, f"{db_level:.0f}", (bar_x - 8, bar_bottom + 16), FONT, 0.35, WHITE, 1)
        cv2.putText(frame, "dB", (bar_x - 3, bar_bottom + 28), FONT, 0.3, WHITE, 1)

        # Cough indicator
        try:
            cough_trainer = getattr(self._audio, '_cough_trainer', None)
            if cough_trainer and getattr(cough_trainer, '_is_trained', False):
                cv2.putText(frame, "COUGH", (bar_x - 15, bar_top - 10), FONT, 0.35, CYAN, 1)
                cv2.circle(frame, (bar_x + 5, bar_top - 20), 4, GREEN, -1)
        except Exception:
            pass

    def _draw_bed_zones(self, frame):
        """Draw subtle bed zone and floor zone guide lines."""
        h, w = frame.shape[:2]

        try:
            from utils.config import Config
            bed_top = int(h * Config.BED_ZONE_TOP)
            bed_bottom = int(h * Config.BED_ZONE_BOTTOM)
            floor_line = int(h * 0.75)
        except Exception:
            bed_top = int(h * 0.25)
            bed_bottom = int(h * 0.65)
            floor_line = int(h * 0.75)

        # Dashed bed zone lines (subtle)
        for x in range(0, w, 20):
            cv2.line(frame, (x, bed_top), (min(x + 10, w), bed_top), (100, 100, 0), 1)
            cv2.line(frame, (x, bed_bottom), (min(x + 10, w), bed_bottom), (100, 100, 0), 1)

        # Floor zone line (red dashed)
        for x in range(0, w, 20):
            cv2.line(frame, (x, floor_line), (min(x + 10, w), floor_line), (0, 0, 100), 1)

        # Labels (small, right side)
        cv2.putText(frame, "BED", (w - 70, bed_top + 15), FONT, 0.35, (100, 100, 0), 1)
        cv2.putText(frame, "FLOOR", (w - 80, floor_line + 15), FONT, 0.35, (0, 0, 150), 1)

