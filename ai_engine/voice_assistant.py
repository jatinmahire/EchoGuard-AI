"""
EchoGuard -- Voice Assistant (Phase 2.5)
Wake-word activated voice assistant for patient interaction.

Features:
    - Wake word detection: "AI Nurse" / "Hey Nurse"
    - 5-minute conversation mode after activation
    - Distress phrase detection during conversation
    - Alert generation on help requests
    - Non-blocking, runs in daemon thread
    - Graceful fallback if speech recognition unavailable
"""

import threading
import time
import numpy as np
from datetime import datetime
from utils.logger import get_logger
from utils.config import Config

log = get_logger("VOICE")


class VoiceAssistant:
    """
    Wake-word voice assistant for patient monitoring.

    Listens for "AI Nurse" wake word, then enters a 5-minute
    conversation mode where the patient can speak and the system
    will respond via text-to-speech (or forward to Mini-Omni2).

    Usage:
        assistant = VoiceAssistant(omni_client, event_queue)
        assistant.start()
        ...
        assistant.stop()
    """

    # Wake word phrases (case-insensitive matching)
    WAKE_WORDS = ["ai nurse", "hey nurse", "nurse", "help me"]

    # Distress phrases that trigger immediate alerts
    DISTRESS_PHRASES = [
        "help", "help me", "i fell", "i'm falling", "i can't breathe",
        "i'm in pain", "call a nurse", "call doctor", "emergency",
        "i'm hurt", "i need help", "somebody help", "it hurts",
        "i can't move", "i'm bleeding", "chest pain", "can't breathe",
    ]

    # Conversation timeout (seconds)
    CONVERSATION_TIMEOUT = 300  # 5 minutes

    # Listen interval between wake word checks
    LISTEN_INTERVAL = 2.0  # seconds

    def __init__(self, omni_client=None, event_queue=None):
        self._omni = omni_client
        self._queue = event_queue

        self._running = False
        self._thread = None
        self._lock = threading.Lock()

        # State
        self._mode = "passive"  # "passive" or "conversation"
        self._conversation_start = 0
        self._last_interaction = 0

        # Response rate limiting
        self._response_cooldown = Config.VOICE_RESPONSE_COOLDOWN
        self._max_responses = Config.MAX_CONVERSATION_RESPONSES
        self._response_count = 0
        self._last_response_time = 0

        # Speech modules (lazy loaded)
        self._sd = None
        self._recognizer = None
        self._mic_available = False
        self._sr_available = False
        self._voice_stream = None  # persistent InputStream

        # Stats
        self._activations = 0
        self._distress_alerts = 0
        self._conversations_completed = 0

        # Crash / recovery tracking
        self._error = None
        self._restart_count = 0
        self._crashed = False

        log.info("VoiceAssistant initialized (passive mode)")

    # ── Lifecycle ────────────────────────────────────────────────

    def start(self):
        """Start the voice assistant listening loop."""
        if self._running:
            log.warning("VoiceAssistant already running")
            return

        self._running = True
        self._crashed = False
        self._error = None
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        log.info("VoiceAssistant started (listening for wake word)")

    def stop(self):
        """Stop the voice assistant."""
        self._running = False
        if self._voice_stream is not None:
            try:
                self._voice_stream.stop()
                self._voice_stream.close()
            except Exception:
                pass
            self._voice_stream = None
        if self._thread:
            self._thread.join(timeout=5)
        log.info("VoiceAssistant stopped")

    # ── Module Loading ───────────────────────────────────────────

    def _init_speech(self) -> bool:
        """Initialize speech recognition and microphone with persistent InputStream."""
        # Try sounddevice for mic
        try:
            import sounddevice as sd
            self._sd = sd
            sd.query_devices(kind="input")
            self._voice_stream = sd.InputStream(
                samplerate=Config.AUDIO_SAMPLE_RATE,
                channels=1,
                dtype="float32",
            )
            self._voice_stream.start()
            self._mic_available = True
            log.info("VoiceAssistant: microphone available")
        except Exception as e:
            self._mic_available = False
            log.warning(f"VoiceAssistant: microphone not available: {e}")

        # Try speech_recognition
        try:
            import speech_recognition as sr
            self._recognizer = sr.Recognizer()
            self._sr_available = True
            log.info("VoiceAssistant: speech recognition available")
        except ImportError:
            self._sr_available = False
            log.warning(
                "VoiceAssistant: speech_recognition not installed. "
                "Using audio-level detection only."
            )

        return self._mic_available

    # ── Main Listen Loop ─────────────────────────────────────────

    def _listen_loop(self):
        """
        Main listening loop. In passive mode, listens for wake word.
        In conversation mode, processes speech for 5 minutes.
        """
        try:
            self._init_speech()

            while self._running:
                try:
                    if self._mode == "passive":
                        self._passive_listen()
                    elif self._mode == "conversation":
                        self._conversation_listen()

                except Exception as e:
                    log.error(f"VoiceAssistant error (recoverable): {e}")
                    self._error = str(e)
                    time.sleep(1.0)

        except Exception as fatal:
            self._error = str(fatal)
            self._crashed = True
            self._running = False
            log.error(f"VoiceAssistant CRASHED: {fatal}")

    def _passive_listen(self):
        """Listen for the wake word in passive mode."""
        if not self._mic_available:
            time.sleep(self.LISTEN_INTERVAL)
            return

        # Record a short audio clip
        text = self._listen_and_recognize(duration=3.0)

        if text:
            text_lower = text.lower().strip()
            log.info(f"[VOICE] Heard: '{text_lower}'")

            # Check for wake word
            for wake in self.WAKE_WORDS:
                if wake in text_lower:
                    self._activate_conversation()
                    return

            # Check for immediate distress even in passive mode
            if self._check_distress(text_lower):
                self._send_distress_alert(text_lower, source="passive")

        time.sleep(0.5)

    def _conversation_listen(self):
        """Active conversation mode -- process speech for up to 5 minutes."""
        # Check timeout
        elapsed = time.time() - self._conversation_start
        if elapsed > self.CONVERSATION_TIMEOUT:
            self._end_conversation("timeout")
            return

        if not self._mic_available:
            time.sleep(1.0)
            return

        # Listen for patient speech
        text = self._listen_and_recognize(duration=5.0)

        if text:
            text_lower = text.lower().strip()
            self._last_interaction = time.time()
            log.info(f"[VOICE] Patient says: '{text_lower}'")

            # Check for distress phrases
            if self._check_distress(text_lower):
                self._send_distress_alert(text_lower, source="conversation")
                return

            # Check for goodbye / end conversation
            if any(w in text_lower for w in ["goodbye", "bye", "thank you", "thanks", "stop"]):
                self._end_conversation("patient_ended")
                return

            # Check response limit
            if self._response_count >= self._max_responses:
                log.info("[VOICE] Conversation limit reached.")
                self._speak(
                    "I will pause our conversation for now. "
                    "If you need help again, say AI Nurse."
                )
                self._end_conversation("response_limit")
                return

            # Enforce response cooldown
            since_last = time.time() - self._last_response_time
            if since_last < self._response_cooldown:
                time.sleep(self._response_cooldown - since_last)

            # Forward to Mini-Omni2 for conversational response
            self._respond_to_patient(text)

        else:
            # No speech detected -- check inactivity timeout (60s silence)
            if time.time() - self._last_interaction > 60:
                self._end_conversation("inactivity")

        time.sleep(0.3)

    # ── Conversation Management ──────────────────────────────────

    def _activate_conversation(self):
        """Activate the 5-minute conversation mode."""
        self._mode = "conversation"
        self._conversation_start = time.time()
        self._last_interaction = time.time()
        self._activations += 1
        self._response_count = 0  # reset per-conversation counter

        log.info("[VOICE] Wake word detected! Entering conversation mode (5 min)")

        # Greet the patient
        self._speak("Hello! I'm your AI Nurse. How can I help you?")

    def _end_conversation(self, reason: str):
        """End the conversation and return to passive listening."""
        self._mode = "passive"
        self._conversations_completed += 1

        duration = round(time.time() - self._conversation_start, 1)
        log.info(
            f"[VOICE] Conversation ended ({reason}), "
            f"duration={duration}s"
        )

        if reason == "timeout":
            self._speak("Our conversation time is up. I'll keep monitoring. Call me anytime!")
        elif reason == "patient_ended":
            self._speak("Goodbye! I'll be here if you need me.")
        elif reason == "inactivity":
            self._speak("I haven't heard from you in a while. Returning to monitoring mode.")
        elif reason == "response_limit":
            pass  # already spoke the limit message

    # ── Distress Detection ───────────────────────────────────────

    def _check_distress(self, text: str) -> bool:
        """Check if the spoken text contains distress phrases."""
        for phrase in self.DISTRESS_PHRASES:
            if phrase in text:
                return True
        return False

    def _send_distress_alert(self, text: str, source: str):
        """Generate an alert from detected distress speech."""
        self._distress_alerts += 1

        alert = {
            "alert_type": "Patient Voice Distress",
            "severity": Config.SEVERITY_HIGH,
            "confidence": 0.85,
            "source": f"voice_{source}",
            "spoken_text": text[:200],
            "timestamp": datetime.now().isoformat(),
        }

        log.warning(f"[VOICE] DISTRESS DETECTED: '{text[:50]}...'")

        if self._queue:
            try:
                self._queue.enqueue({
                    "type": "alert",
                    "data": alert,
                    "timestamp": datetime.now().isoformat(),
                })
            except Exception as e:
                log.error(f"Failed to enqueue voice alert: {e}")

        # Respond to the patient
        self._speak("I've heard your call. Alerting the nursing station now. Help is on the way.")

        # If in passive mode, auto-activate conversation
        if self._mode == "passive":
            self._activate_conversation()

    # ── Speech Recognition ───────────────────────────────────────

    def _listen_and_recognize(self, duration: float) -> str | None:
        """
        Record audio for `duration` seconds and attempt speech-to-text.
        Uses persistent InputStream.read() to avoid PortAudio crashes.

        Returns recognized text, or None if nothing detected.
        """
        if not self._mic_available:
            return None

        try:
            if self._voice_stream is None or not self._voice_stream.active:
                return None

            # Read audio from persistent stream
            n_samples = int(Config.AUDIO_SAMPLE_RATE * duration)
            recording, overflowed = self._voice_stream.read(n_samples)

            audio = recording.flatten()

            # Handle NaN/inf values from audio driver
            if not np.all(np.isfinite(audio)):
                audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)

            # Normalize to [-1, 1] to prevent overflow
            peak = np.max(np.abs(audio))
            if peak > 0 and np.isfinite(peak):
                audio = audio / peak
            else:
                return None  # No valid audio

            # Check audio level (skip if too quiet -- no speech)
            rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
            if rms < 0.01:
                return None  # Silence

            # Try speech recognition
            if self._sr_available and self._recognizer:
                return self._recognize_with_sr(audio, duration)

            # Fallback: no SR available, just detect audio presence
            if rms > 0.05:
                log.info("[VOICE] Audio detected (no speech recognition available)")
            return None

        except Exception as e:
            log.warning(f"[VOICE] Recording failed: {e}")
            return None

    def _recognize_with_sr(self, audio: np.ndarray, duration: float) -> str | None:
        """Use speech_recognition to convert audio to text."""
        try:
            import speech_recognition as sr

            # Convert float32 audio to int16 for speech_recognition
            audio_clipped = np.clip(audio, -1.0, 1.0)
            audio_int16 = (audio_clipped * 32767).astype(np.int16)

            audio_data = sr.AudioData(
                audio_int16.tobytes(),
                sample_rate=Config.AUDIO_SAMPLE_RATE,
                sample_width=2,  # 16-bit
            )

            # Try Google Speech Recognition (free, no API key)
            text = self._recognizer.recognize_google(audio_data)
            return text

        except Exception:
            # Speech not recognized or network error
            return None

    # ── Text-to-Speech ───────────────────────────────────────────

    def _speak(self, text: str):
        """
        Respond to the patient with text-to-speech.
        Falls back to logging if TTS is not available.
        """
        log.info(f"[VOICE] AI Nurse: {text}")

        # If Mini-Omni2 is available, use it for TTS
        if self._omni and self._omni.is_ready:
            try:
                self._omni.send_prompt(text)
                return
            except Exception:
                pass

        # Fallback: try pyttsx3 for local TTS
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
            return
        except ImportError:
            pass
        except Exception as e:
            log.warning(f"[VOICE] TTS error: {e}")

    # ── Mini-Omni2 Conversation ──────────────────────────────────

    def _respond_to_patient(self, patient_text: str):
        """Forward patient speech to Mini-Omni2 for conversational response."""
        self._response_count += 1
        self._last_response_time = time.time()

        if self._omni and self._omni.is_ready:
            try:
                prompt = (
                    f"You are a caring AI nurse assistant talking to a hospital patient. "
                    f"The patient said: \"{patient_text}\". "
                    f"Respond briefly, warmly, and helpfully. "
                    f"If they seem to be in distress or pain, ask followup questions."
                )
                result = self._omni.send_prompt(prompt)
                if result:
                    response_text = result if isinstance(result, str) else str(result)
                    self._speak(response_text[:300])
                    return
            except Exception as e:
                log.warning(f"[VOICE] Omni conversation failed: {e}")

        # Fallback responses
        self._speak("I understand. Let me check on that for you. Is there anything else?")

    # ── State Access ─────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def mode(self) -> str:
        """Current mode: 'passive' or 'conversation'."""
        return self._mode

    @property
    def activations(self) -> int:
        """Number of times the wake word was detected."""
        return self._activations

    @property
    def distress_alerts(self) -> int:
        """Number of voice-based distress alerts sent."""
        return self._distress_alerts

    @property
    def conversations_completed(self) -> int:
        return self._conversations_completed

    @property
    def status(self) -> str:
        if self._crashed:
            return "error"
        if not self._running:
            return "standby"
        if self._mode == "conversation":
            return "conversation"
        return "listening"

    @property
    def has_crashed(self) -> bool:
        return self._crashed

    @property
    def last_error(self) -> str | None:
        return self._error

    @property
    def restart_count(self) -> int:
        return self._restart_count

    def reset(self):
        """Reset internal state for a clean restart by the supervisor."""
        self.stop()
        self._restart_count += 1
        self._crashed = False
        self._error = None
        self._mode = "passive"
        self._response_count = 0
        log.info(f"VoiceAssistant reset (restart #{self._restart_count})")

    @property
    def response_count(self) -> int:
        """Responses given in the current conversation."""
        return self._response_count

    @property
    def stats(self) -> dict:
        return {
            "status": self.status,
            "mode": self._mode,
            "activations": self._activations,
            "distress_alerts": self._distress_alerts,
            "conversations_completed": self._conversations_completed,
            "response_count": self._response_count,
        }
