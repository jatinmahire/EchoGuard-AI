"""
EchoGuard -- Audio Pipeline (YAMNet)
Captures microphone audio using sounddevice and classifies sounds with
TensorFlow Hub's YAMNet model for patient monitoring.

Features:
    - Overlapping sliding windows (50% overlap via circular buffer)
    - YAMNet 521-class sound classification
    - Per-event cooldown to prevent spam
    - Automatic microphone reconnection on failure
    - Graceful degraded mode if mic/model unavailable
"""

import threading
import time
import numpy as np
from collections import deque
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config
from ai_engine.cough_trainer import CoughTrainer, compute_decibel

log = get_logger("AUDIO")

# ── YAMNet class-to-event mapping ────────────────────────────────
YAMNET_EVENT_MAP = {
    # Cough
    "Cough":              "cough",
    "Throat clearing":    "cough",
    # Impact sounds
    "Thump, thud":        "impact_sound",
    "Bang":               "impact_sound",
    "Crash":              "impact_sound",
    "Slam":               "impact_sound",
    "Knock":              "impact_sound",
    "Breaking":           "impact_sound",
    # Distress
    "Crying, sobbing":    "distress_voice",
    "Whimper":            "distress_voice",
    "Screaming":          "distress_voice",
    "Groan":              "distress_voice",
    "Moan":               "distress_voice",
    "Sigh":               "distress_voice",
    "Wail, moan":         "distress_voice",
    # Shouting
    "Shout":              "shouting",
    "Yell":               "shouting",
    "Battle cry":         "shouting",
    # Speech (informational)
    "Speech":             "speech",
    "Conversation":       "speech",
    "Narration, monologue": "speech",
}


class AudioPipeline:
    """
    Audio AI pipeline for patient sound monitoring.

    Uses a circular audio buffer with 50% overlapping windows so
    YAMNet inference runs every AUDIO_STEP_SEC (1.5s by default)
    on a full AUDIO_WINDOW_SEC (3s) window of audio.

    Timeline example at default settings:
        Window 1: 0.0s -- 3.0s
        Window 2: 1.5s -- 4.5s
        Window 3: 3.0s -- 6.0s
    """

    def __init__(self):
        self._running = False
        self._thread = None
        self._latest_event = None
        self._lock = threading.Lock()

        # Audio config
        self.sample_rate = Config.AUDIO_SAMPLE_RATE
        self.window_sec = Config.AUDIO_WINDOW_SEC
        self.step_sec = Config.AUDIO_STEP_SEC
        self.confidence_threshold = Config.AUDIO_CONFIDENCE_THRESHOLD

        # Derived sizes
        self._window_samples = int(self.sample_rate * self.window_sec)
        self._step_samples = int(self.sample_rate * self.step_sec)

        # ── Circular audio buffer ────────────────────────────────
        self._audio_buffer = np.zeros(self._window_samples, dtype=np.float32)
        self._buffer_pos = 0  # Write position in circular buffer

        # YAMNet model (lazy loaded)
        self._model = None
        self._class_names = None
        self._model_loaded = False

        # Per-event cooldown
        self._event_cooldowns = dict(Config.AUDIO_EVENT_COOLDOWNS)
        self._last_event_times = {}

        # Cough tracking
        self._cough_timestamps = []
        self._cough_repeat_window = 15
        self._cough_repeat_threshold = 3

        # ── Microphone state ─────────────────────────────────────
        self._mic_available = False
        self._mic_reconnect_delay = Config.MIC_RECONNECT_DELAY
        self._reconnect_count = 0
        self._consecutive_mic_failures = 0
        self._sd = None  # sounddevice module reference
        self._input_stream = None  # persistent InputStream to avoid stop/start crashes

        # ── Crash / recovery ─────────────────────────────────────
        self._error = None
        self._restart_count = 0
        self._crashed = False

        # ── Personal cough model ─────────────────────────────
        self.cough_trainer = CoughTrainer()
        self._latest_decibel = 0.0
        self._latest_audio_window = None    # for cough training access

        log.info("AudioPipeline initialized (standby)")

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start the audio capture and classification loop."""
        if self._running:
            log.warning("AudioPipeline already running")
            return

        self._running = True
        self._crashed = False
        self._error = None
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        log.info(
            f"AudioPipeline started -- {self.sample_rate}Hz, "
            f"{self.window_sec}s window, {self.step_sec}s step (50% overlap)"
        )

    def stop(self):
        """Stop the audio pipeline gracefully."""
        self._running = False
        self._close_input_stream()
        if self._thread:
            self._thread.join(timeout=5)
        log.info("AudioPipeline stopped")

    def reset(self):
        """Reset internal state for a clean restart by the supervisor."""
        self.stop()
        self._restart_count += 1
        self._latest_event = None
        self._crashed = False
        self._cough_timestamps = []
        self._last_event_times = {}
        self._audio_buffer = np.zeros(self._window_samples, dtype=np.float32)
        self._buffer_pos = 0
        self._consecutive_mic_failures = 0
        log.info(f"AudioPipeline reset (restart #{self._restart_count})")

    # ── YAMNet Model Loading ─────────────────────────────────────

    def _load_yamnet(self) -> bool:
        """Load YAMNet model from TensorFlow Hub."""
        try:
            log.info("Loading YAMNet model from TensorFlow Hub...")
            import tensorflow_hub as hub
            import csv

            self._model = hub.load("https://tfhub.dev/google/yamnet/1")

            class_map_path = self._model.class_map_path().numpy().decode("utf-8")
            self._class_names = []
            with open(class_map_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self._class_names.append(row["display_name"])

            self._model_loaded = True
            log.info(f"YAMNet loaded successfully ({len(self._class_names)} classes)")
            return True

        except Exception as e:
            log.error(f"Failed to load YAMNet model: {e}")
            log.warning("AudioPipeline running in DEGRADED mode (no classification)")
            self._model_loaded = False
            return False

    # ── Microphone Management ────────────────────────────────────

    def _init_microphone(self) -> bool:
        """Try to initialize the microphone via sounddevice with persistent InputStream."""
        try:
            import sounddevice as sd
            self._sd = sd
            # Quick test: query default device
            sd.query_devices(kind="input")
            # Create a persistent InputStream to avoid PortAudio stop/start crashes
            self._input_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=Config.AUDIO_CHANNELS,
                dtype="float32",
                blocksize=self._step_samples,
            )
            self._input_stream.start()
            self._mic_available = True
            self._consecutive_mic_failures = 0
            log.info("Microphone available via sounddevice")
            log.info("MIC: audio stream active")
            return True
        except Exception as e:
            self._mic_available = False
            log.warning(f"Microphone not available: {e}")
            return False

    def _close_input_stream(self):
        """Close the persistent InputStream if open."""
        if self._input_stream is not None:
            try:
                self._input_stream.stop()
                self._input_stream.close()
            except Exception:
                pass
            self._input_stream = None

    def _reconnect_microphone(self) -> bool:
        """Attempt to reconnect the microphone."""
        self._reconnect_count += 1
        log.info(f"[AUDIO] Attempting mic reconnect (#{self._reconnect_count})")
        self._close_input_stream()
        try:
            import sounddevice as sd
            self._sd = sd
            sd.query_devices(kind="input")
            self._input_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=Config.AUDIO_CHANNELS,
                dtype="float32",
                blocksize=self._step_samples,
            )
            self._input_stream.start()
            self._mic_available = True
            self._consecutive_mic_failures = 0
            log.info("[AUDIO] Microphone reconnected successfully")
            log.info("MIC: audio stream active")
            return True
        except Exception as e:
            self._mic_available = False
            log.warning(f"[AUDIO] Mic reconnect failed: {e}")
            return False

    # ── Event Cooldown ───────────────────────────────────────────

    def _is_event_cooled_down(self, event_type: str) -> bool:
        """Check if this event type has cleared its cooldown."""
        cooldown = self._event_cooldowns.get(event_type, 2)
        last_time = self._last_event_times.get(event_type, 0)
        now = time.time()

        if now - last_time < cooldown:
            log.info(f"[AUDIO] Suppressed duplicate event: {event_type}")
            return False

        self._last_event_times[event_type] = now
        return True

    # ── Capture Loop (Overlapping Windows) ───────────────────────

    def _capture_loop(self):
        """
        Main capture loop with overlapping sliding windows.

        Records audio in step_sec chunks (1.5s) and appends to a circular
        buffer. After each step, runs YAMNet on the full window_sec (3s)
        buffer. This gives 50% overlap between consecutive windows.
        """
        try:
            self._load_yamnet()
            self._init_microphone()

            last_reconnect_attempt = 0

            while self._running:
                try:
                    # ── Microphone unavailable: degraded mode ────
                    if not self._mic_available:
                        now = time.time()
                        if now - last_reconnect_attempt >= self._mic_reconnect_delay:
                            last_reconnect_attempt = now
                            self._reconnect_microphone()
                        time.sleep(1.0)
                        continue

                    # ── Record one step chunk (1.5s) ─────────────
                    chunk = self._record_step()

                    if chunk is None:
                        self._consecutive_mic_failures += 1
                        log.warning(
                            f"[AUDIO] Recording failed "
                            f"({self._consecutive_mic_failures} consecutive)"
                        )
                        if self._consecutive_mic_failures >= 3:
                            self._mic_available = False
                            log.warning("[AUDIO] Entering degraded mode (mic lost)")
                        time.sleep(0.5)
                        continue

                    self._consecutive_mic_failures = 0

                    # ── Append to circular buffer ────────────────
                    self._push_to_buffer(chunk)

                    # ── Run YAMNet on full window ────────────────
                    if self._model_loaded:
                        window = self._get_window()
                        self._latest_audio_window = window  # share for training
                        self._latest_decibel = compute_decibel(window)

                        event = self._classify_audio(window)

                        if (event
                                and event["confidence"] >= self.confidence_threshold
                                and self._is_event_cooled_down(event["event"])):
                            with self._lock:
                                self._latest_event = event

                        # ── Personal cough detection ───────────────
                        if self.cough_trainer.is_trained:
                            cough_result = self.cough_trainer.predict(window)
                            if (cough_result
                                    and cough_result["is_cough"]
                                    and self._is_event_cooled_down("personal_cough")):
                                personal_event = {
                                    "event": "personal_cough",
                                    "confidence": cough_result["probability"],
                                    "db_level": cough_result["db_level"],
                                    "timestamp": datetime.now().isoformat(),
                                    "details": {
                                        "source": "personal_model",
                                        "db_level": cough_result["db_level"],
                                    },
                                }
                                with self._lock:
                                    self._latest_event = personal_event
                                log.info(
                                    f"[COUGH] Personal cough detected "
                                    f"(prob={cough_result['probability']:.2f}, "
                                    f"dB={cough_result['db_level']:.0f})"
                                )

                except Exception as e:
                    log.error(f"Audio pipeline error (recoverable): {e}")
                    self._error = str(e)
                    time.sleep(1.0)

        except Exception as fatal:
            self._error = str(fatal)
            self._crashed = True
            self._running = False
            log.error(f"AudioPipeline CRASHED: {fatal}")

    def _record_step(self) -> np.ndarray:
        """
        Record one step-sized audio chunk (default 1.5s).
        Uses a persistent InputStream.read() to avoid PortAudio stop/start
        crashes (Windows access violation in sd.rec/sd.stop cycle).
        Returns 1D float32 array, or None on failure.
        """
        try:
            if self._input_stream is None or not self._input_stream.active:
                return None

            recording, overflowed = self._input_stream.read(self._step_samples)
            if overflowed:
                log.debug("[AUDIO] Input overflow (some audio may be lost)")

            audio = recording.flatten()
            peak = np.max(np.abs(audio))
            if peak > 0:
                audio = audio / peak

            return audio

        except Exception as e:
            log.warning(f"[AUDIO] Mic recording error: {e}")
            return None

    def _push_to_buffer(self, chunk: np.ndarray):
        """
        Push a step-sized chunk into the circular buffer.
        Shifts old data left and appends new data on the right.
        """
        chunk_len = len(chunk)
        if chunk_len >= self._window_samples:
            # Chunk is bigger than window; just take the last window_samples
            self._audio_buffer[:] = chunk[-self._window_samples:]
        else:
            # Shift buffer left by chunk_len and append
            self._audio_buffer = np.roll(self._audio_buffer, -chunk_len)
            self._audio_buffer[-chunk_len:] = chunk

    def _get_window(self) -> np.ndarray:
        """Return the current full window from the circular buffer."""
        return self._audio_buffer.copy()

    # ── YAMNet Classification ────────────────────────────────────

    def _classify_audio(self, audio_data: np.ndarray) -> dict:
        """Classify an audio window using YAMNet."""
        if not self._model_loaded or self._model is None:
            return None

        try:
            import tensorflow as tf

            waveform = tf.cast(audio_data, tf.float32)
            scores, embeddings, spectrogram = self._model(waveform)
            mean_scores = tf.reduce_mean(scores, axis=0).numpy()

            top_idx = np.argmax(mean_scores)
            top_score = float(mean_scores[top_idx])
            top_class = (
                self._class_names[top_idx]
                if top_idx < len(self._class_names)
                else "Unknown"
            )

            event_type = YAMNET_EVENT_MAP.get(top_class)
            if event_type is None:
                return None

            # Repeated cough detection
            if event_type == "cough":
                now = time.time()
                self._cough_timestamps.append(now)
                self._cough_timestamps = [
                    t for t in self._cough_timestamps
                    if now - t < self._cough_repeat_window
                ]
                if len(self._cough_timestamps) >= self._cough_repeat_threshold:
                    event_type = "repeated_cough"
                    top_score = min(0.95, top_score + 0.1)

            top5_idx = np.argsort(mean_scores)[-5:][::-1]
            top5 = [
                (self._class_names[i], round(float(mean_scores[i]), 3))
                for i in top5_idx if i < len(self._class_names)
            ]

            return {
                "event": event_type,
                "confidence": round(top_score, 2),
                "timestamp": datetime.now().isoformat(),
                "details": {
                    "yamnet_class": top_class,
                    "top5": top5,
                    "window_sec": self.window_sec,
                    "overlap": "50%",
                },
            }

        except Exception as e:
            log.error(f"YAMNet classification error: {e}")
            return None

    # ── State Access ─────────────────────────────────────────────

    def get_latest_event(self):
        """Get the most recent audio detection event. Thread-safe."""
        with self._lock:
            event = self._latest_event
            self._latest_event = None
            return event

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
        """Number of times the microphone was reconnected."""
        return self._reconnect_count

    @property
    def mic_available(self) -> bool:
        """Whether the microphone is currently available."""
        return self._mic_available

    @property
    def model_loaded(self) -> bool:
        """Whether the YAMNet model is loaded and ready."""
        return self._model_loaded

    @property
    def status(self) -> str:
        if self._crashed:
            return "error"
        if self._running and not self._mic_available:
            return "degraded_no_mic"
        if self._running and not self._model_loaded:
            return "degraded_no_model"
        return "running" if self._running else "standby"
