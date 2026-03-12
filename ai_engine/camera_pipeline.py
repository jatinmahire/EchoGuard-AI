"""
EchoGuard — Camera (Vision) Pipeline
Captures frames from the laptop webcam using OpenCV and detects patient
movement events (fall, abnormal motion, standing on bed).

Detection strategy:
    1. Background subtraction -> detects any movement
    2. Contour analysis -> measures motion magnitude and position
    3. Vertical displacement tracking -> detects sudden downward motion (fall)
    4. Position zone analysis -> detects body on floor vs. in bed

Stability features:
    - Per-event cooldown to prevent duplicate spam
    - Automatic webcam reconnect on frame read failures
"""

import cv2
import numpy as np
import threading
import time
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config

log = get_logger("VISION")


class CameraPipeline:
    """
    Vision AI pipeline for patient monitoring.

    Uses OpenCV background subtraction + contour analysis to detect
    patient movement events from the laptop webcam.

    Lifecycle:
        pipeline = CameraPipeline()
        pipeline.start()
        event = pipeline.get_latest_event()
        pipeline.stop()
    """

    def __init__(self, camera_index: int = 0):
        self._running = False
        self._thread = None
        self._latest_event = None
        self._lock = threading.Lock()
        self._camera_index = camera_index
        self._cap = None

        # Config
        self.fps = Config.VISION_FPS
        self.resolution = Config.VISION_RESOLUTION
        self.confidence_threshold = Config.VISION_CONFIDENCE_THRESHOLD

        # Background subtraction model
        self._bg_subtractor = None

        # Motion tracking state
        self._prev_centroid_y = None
        self._motion_history = []
        self._frame_count = 0

        # Detection thresholds
        self._min_contour_area = 3000
        self._fall_velocity_threshold = 60
        self._floor_zone_ratio = 0.75
        self._bed_zone_ratio = 0.25
        self._motion_magnitude_threshold = 15000

        # ── Per-event cooldown state ─────────────────────────────
        self._event_cooldowns = dict(Config.CAMERA_EVENT_COOLDOWNS)
        self._last_event_times = {}   # event_type -> last timestamp (float)

        # ── Webcam reconnect state ───────────────────────────────
        self._consecutive_failures = 0
        self._max_failed_frames = Config.CAMERA_MAX_FAILED_FRAMES
        self._reconnect_delay = Config.CAMERA_RECONNECT_DELAY
        self._reconnect_count = 0

        # ── Crash / recovery tracking ────────────────────────────
        self._error = None
        self._restart_count = 0
        self._crashed = False

        # ── Temporal smoothing buffers (false-alert reduction) ───
        self._standing_on_bed_first = 0.0   # first-seen timestamp
        self._standing_on_bed_last = 0.0
        self._patient_walking_first = 0.0
        self._patient_walking_last = 0.0

        # ── Shared frame / contours for bedside monitor ──────────
        self._latest_frame = None      # numpy array (BGR)
        self._latest_contours = []     # list of cv2 contours

        # ── Bed fall trajectory tracking ────────────────────────
        self._centroid_history = []     # last 5 (cy, timestamp) for trajectory
        self._bed_zone_top = Config.BED_ZONE_TOP
        self._bed_zone_bottom = Config.BED_ZONE_BOTTOM
        self._bed_fall_velocity = Config.BED_FALL_VELOCITY
        self._bed_fall_aspect_ratio = Config.BED_FALL_ASPECT_RATIO

        log.info("CameraPipeline initialized (standby)")

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start the camera capture and analysis loop in a background thread."""
        if self._running:
            log.warning("CameraPipeline already running")
            return

        self._running = True
        self._crashed = False
        self._error = None
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        log.info(f"CameraPipeline started -- {self.fps} FPS, resolution {self.resolution}")

    def stop(self):
        """Stop the camera pipeline gracefully and release the webcam."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        self._release_camera()
        log.info("CameraPipeline stopped")

    def reset(self):
        """Reset internal state for a clean restart by the supervisor."""
        self.stop()
        self._restart_count += 1
        self._latest_event = None
        self._crashed = False
        self._prev_centroid_y = None
        self._motion_history = []
        self._frame_count = 0
        self._consecutive_failures = 0
        self._last_event_times = {}
        self._bg_subtractor = None
        log.info(f"CameraPipeline reset (restart #{self._restart_count})")

    def _release_camera(self):
        """Safely release the webcam."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None
            log.info("Webcam released")

    # ── Camera Init / Reconnect ──────────────────────────────────

    def _init_camera(self) -> bool:
        """Initialize the webcam and background subtractor."""
        try:
            self._release_camera()
            self._cap = cv2.VideoCapture(self._camera_index)
            if not self._cap.isOpened():
                log.error(f"Cannot open webcam (index {self._camera_index})")
                return False

            w, h = self.resolution
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=300, varThreshold=50, detectShadows=True,
            )

            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            log.info(f"Webcam opened: {actual_w}x{actual_h}")
            log.info("CAMERA: frame capture active")
            self._consecutive_failures = 0
            return True

        except Exception as e:
            log.error(f"Camera init failed: {e}")
            return False

    def _reconnect_camera(self) -> bool:
        """
        Attempt to reconnect the webcam after repeated frame failures.
        Does NOT stop the pipeline thread.
        """
        self._reconnect_count += 1
        log.warning(f"[CAMERA] Attempting camera reconnect (#{self._reconnect_count})")
        self._release_camera()
        time.sleep(self._reconnect_delay)
        success = self._init_camera()
        if success:
            log.info(f"[CAMERA] Camera reconnected successfully")
            log.info("CAMERA: frame capture active")
        else:
            log.error(f"[CAMERA] Camera reconnect failed")
        return success

    # ── Event Cooldown ───────────────────────────────────────────

    def _is_event_cooled_down(self, event_type: str) -> bool:
        """
        Check if enough time has passed since the last event of this type.

        Returns True if the event should be emitted, False if suppressed.
        """
        cooldown = self._event_cooldowns.get(event_type, 2)
        last_time = self._last_event_times.get(event_type, 0)
        now = time.time()

        if now - last_time < cooldown:
            log.info(f"[CAMERA] Suppressed duplicate event: {event_type}")
            return False

        self._last_event_times[event_type] = now
        return True

    # ── Capture Loop ─────────────────────────────────────────────

    def _capture_loop(self):
        """Main capture loop -- runs in background thread."""
        try:
            if not self._init_camera():
                self._error = "Failed to initialize webcam"
                self._crashed = True
                self._running = False
                return

            frame_interval = 1.0 / self.fps

            while self._running:
                try:
                    loop_start = time.time()

                    ret, frame = self._cap.read()
                    if not ret:
                        self._consecutive_failures += 1
                        log.warning(f"[CAMERA] Frame capture failed ({self._consecutive_failures}/{self._max_failed_frames})")

                        if self._consecutive_failures >= self._max_failed_frames:
                            if not self._reconnect_camera():
                                time.sleep(1.0)
                            continue

                        time.sleep(0.5)
                        continue

                    # Frame read succeeded
                    self._consecutive_failures = 0
                    self._frame_count += 1
                    self._latest_frame = frame  # share with bedside monitor

                    # Analyze the frame
                    event = self._analyze_frame(frame)

                    # Apply cooldown filter and confidence threshold
                    if (event
                            and event["confidence"] >= self.confidence_threshold
                            and self._is_event_cooled_down(event["event"])):
                        with self._lock:
                            self._latest_event = event

                    # Maintain target FPS
                    elapsed = time.time() - loop_start
                    sleep_time = max(0, frame_interval - elapsed)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

                except Exception as e:
                    log.error(f"Vision pipeline error (recoverable): {e}")
                    self._error = str(e)
                    time.sleep(1.0)

        except Exception as fatal:
            self._error = str(fatal)
            self._crashed = True
            self._running = False
            log.error(f"CameraPipeline CRASHED: {fatal}")

        finally:
            self._release_camera()

    # ── Frame Analysis ───────────────────────────────────────────

    def _analyze_frame(self, frame):
        """
        Analyze a single frame for patient movement events.

        Strategy:
            1. Background subtraction to isolate moving objects
            2. Contour analysis for motion magnitude/position
            3. Vertical centroid velocity for fall detection
            4. Zone analysis for floor/bed detection
        """
        if frame is None or self._bg_subtractor is None:
            return None

        h, w = frame.shape[:2]

        # Background subtraction
        fg_mask = self._bg_subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant = [c for c in contours if cv2.contourArea(c) > self._min_contour_area]
        self._latest_contours = significant  # share with bedside monitor

        if not significant:
            if self._frame_count > 30:
                self._prev_centroid_y = None
            return None

        # Motion metrics
        total_area = sum(cv2.contourArea(c) for c in significant)
        largest = max(significant, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return None

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        _, _, bw, bh = cv2.boundingRect(largest)

        # Vertical velocity
        v_velocity = 0
        if self._prev_centroid_y is not None:
            v_velocity = cy - self._prev_centroid_y
        self._prev_centroid_y = cy

        self._motion_history.append(total_area)
        if len(self._motion_history) > 10:
            self._motion_history.pop(0)

        now = datetime.now().isoformat()
        pos = {"x": cx, "y": cy}

        # ── BED FALL detection (priority — checks trajectory) ────
        # Track centroid history for trajectory analysis
        self._centroid_history.append((cy, time.time()))
        if len(self._centroid_history) > 5:
            self._centroid_history.pop(0)

        # Check if centroid moved from bed zone to floor zone rapidly
        in_bed_zone = self._bed_zone_top * h < cy < self._bed_zone_bottom * h
        in_floor_zone = cy > self._floor_zone_ratio * h
        was_in_bed = False
        if len(self._centroid_history) >= 3:
            oldest_cy = self._centroid_history[0][0]
            was_in_bed = self._bed_zone_top * h < oldest_cy < self._bed_zone_bottom * h

        # Fallen pose: width > height (person lying horizontal)
        is_fallen_pose = bw > bh * self._bed_fall_aspect_ratio

        if was_in_bed and in_floor_zone and v_velocity > self._bed_fall_velocity:
            conf = min(0.96, 0.6 + (v_velocity / 150) + (total_area / 60000))
            return {"event": "bed_fall", "confidence": round(conf, 2),
                    "timestamp": now, "details": {
                        "velocity": round(v_velocity, 1), "area": total_area,
                        "pos": pos, "trajectory": "bed_to_floor",
                        "fallen_pose": is_fallen_pose}}

        if was_in_bed and is_fallen_pose and total_area > self._min_contour_area * 3:
            conf = min(0.90, 0.5 + (total_area / 40000))
            return {"event": "bed_fall", "confidence": round(conf, 2),
                    "timestamp": now, "details": {
                        "velocity": round(v_velocity, 1), "area": total_area,
                        "pos": pos, "trajectory": "pose_change",
                        "fallen_pose": True}}

        # ── General fall detection (non-bed) ─────────────────────
        if v_velocity > self._fall_velocity_threshold and total_area > self._min_contour_area * 2:
            conf = min(0.95, 0.5 + (v_velocity / 200) + (total_area / 50000))
            return {"event": "possible_fall", "confidence": round(conf, 2),
                    "timestamp": now, "details": {"velocity": round(v_velocity, 1), "area": total_area, "pos": pos}}

        # ── Floor zone ───────────────────────────────────────────
        if cy > h * self._floor_zone_ratio and total_area > self._min_contour_area:
            conf = min(0.90, 0.4 + (cy - h * self._floor_zone_ratio) / (h * 0.25) * 0.4)
            return {"event": "patient_on_floor", "confidence": round(conf, 2),
                    "timestamp": now, "details": {"zone": "floor", "area": total_area, "pos": pos}}

        # ── Standing on bed (temporal smoothing) ─────────────────
        if cy < h * self._bed_zone_ratio and bh > bw * 1.5:
            now_ts = time.time()
            if now_ts - self._standing_on_bed_last > 2.0:
                self._standing_on_bed_first = now_ts
            self._standing_on_bed_last = now_ts
            duration = now_ts - self._standing_on_bed_first
            if duration < Config.STANDING_ON_BED_MIN_SEC:
                return None  # not confirmed yet
            conf = min(0.85, 0.4 + (1 - cy / (h * self._bed_zone_ratio)) * 0.4)
            return {"event": "standing_on_bed", "confidence": round(conf, 2),
                    "timestamp": now, "details": {"zone": "upper", "bbox": {"w": bw, "h": bh}, "pos": pos,
                                                   "sustained_sec": round(duration, 1)}}

        # ── Abnormal movement ────────────────────────────────────
        if total_area > self._motion_magnitude_threshold:
            conf = min(0.85, 0.3 + total_area / 50000)
            return {"event": "abnormal_movement", "confidence": round(conf, 2),
                    "timestamp": now, "details": {"area": total_area, "pos": pos}}

        # ── General motion (every 10th frame, low priority) ──────
        if total_area > self._min_contour_area and self._frame_count % 10 == 0:
            return {"event": "patient_motion", "confidence": round(0.3 + total_area / 30000, 2),
                    "timestamp": now, "details": {"area": total_area, "pos": pos}}

        return None

    # ── State Access ─────────────────────────────────────────────

    def get_latest_event(self):
        """Get the most recent vision detection event. Thread-safe."""
        with self._lock:
            event = self._latest_event
            self._latest_event = None
            return event

    def get_frame_snapshot(self):
        """Capture a frame as JPEG bytes for the reasoning engine."""
        if self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return buf.tobytes()
        return None

    def save_snapshot(self, path: str) -> bool:
        """Save a webcam snapshot to disk as JPEG."""
        if self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                cv2.imwrite(path, frame)
                return True
        return False

    @property
    def is_running(self) -> bool:
        return self._running and not self._crashed

    @property
    def has_crashed(self) -> bool:
        return self._crashed

    @property
    def last_error(self) -> str | None:
        return self._error

    @property
    def restart_count(self) -> int:
        return self._restart_count

    @property
    def reconnect_count(self) -> int:
        """Number of times the webcam was reconnected."""
        return self._reconnect_count

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def status(self) -> str:
        if self._crashed:
            return "error"
        return "running" if self._running else "standby"
