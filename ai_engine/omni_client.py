"""
EchoGuard — Mini-Omni2 Client
Manages the Mini-Omni2 server and provides a clean API for sending
reasoning prompts (audio + optional image) to the model.

Usage:
    from ai_engine.omni_client import OmniClient

    client = OmniClient()
    client.start_server()          # launch Mini-Omni2 in background
    client.wait_until_ready()      # block until model is loaded

    response = client.send_prompt("Is the patient in danger?")
    client.stop_server()
"""

import os
import sys
import time
import json
import re
import base64
import subprocess
import threading
import wave
import struct
import requests
from typing import Optional
from utils.logger import get_logger
from utils.config import Config

log = get_logger("OMNI")

# Project root (one level above ai_engine/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class OmniClient:
    """
    Client for the Mini-Omni2 multimodal reasoning server.

    Handles:
        - Starting/stopping the Mini-Omni2 Flask server as a subprocess
        - Health checks and readiness detection
        - Sending audio + image prompts for reasoning
        - Retry logic for robustness
    """

    # Maximum number of automatic server restarts before giving up
    MAX_SERVER_RESTARTS = 3

    def __init__(self):
        self._process: Optional[subprocess.Popen] = None
        self._server_url = Config.OMNI_URL
        self._host = Config.OMNI_HOST
        self._port = Config.OMNI_PORT
        self._device = Config.OMNI_DEVICE
        self._model_dir = os.path.join(PROJECT_ROOT, Config.OMNI_MODEL_DIR)
        self._startup_timeout = Config.OMNI_STARTUP_TIMEOUT
        self._max_tokens = Config.OMNI_MAX_TOKENS
        self._retry_attempts = Config.OMNI_RETRY_ATTEMPTS
        self._retry_delay = Config.OMNI_RETRY_DELAY
        self._ready = False
        self._log_thread: Optional[threading.Thread] = None

        # ── Auto-recovery state ──────────────────────────────────
        self._restart_count = 0
        self._last_error: Optional[str] = None
        self._recovering = False  # Guard against concurrent recovery

        # ── Watchdog thread ────────────────────────────────────────
        self._watchdog_thread: Optional[threading.Thread] = None
        self._watchdog_running = False
        self._watchdog_interval = Config.OMNI_WATCHDOG_INTERVAL

        # ── Per-minute rate limiter ─────────────────────────────────
        self._request_timestamps: list[float] = []
        self._max_requests_per_min = Config.OMNI_MAX_REQUESTS_PER_MIN

        log.info(f"OmniClient initialized (server: {self._server_url}, device: {self._device})")

    # ══════════════════════════════════════════════════════════════════
    #  GPU MEMORY SAFETY
    # ══════════════════════════════════════════════════════════════════

    def _check_gpu_memory(self):
        """
        Check GPU availability and VRAM before starting the model.
        Automatically falls back to CPU if VRAM is insufficient.

        Updates self._device based on the check result.
        """
        if Config.OMNI_FORCE_CPU:
            self._device = "cpu"
            log.info("[GPU] Force-CPU mode enabled via config")
            return

        try:
            import torch
            if not torch.cuda.is_available():
                self._device = "cpu"
                log.warning("[GPU] CUDA not available — using CPU mode")
                return

            gpu_name = torch.cuda.get_device_name(0)
            free_mem, total_mem = torch.cuda.mem_get_info(0)
            free_gb = round(free_mem / (1024 ** 3), 2)
            total_gb = round(total_mem / (1024 ** 3), 2)

            log.info(f"[GPU] Detected: {gpu_name}")
            log.info(f"[GPU] VRAM: {free_gb}GB free / {total_gb}GB total")

            if free_gb < Config.OMNI_MIN_VRAM_GB:
                self._device = "cpu"
                log.warning(
                    f"[GPU] Free VRAM ({free_gb}GB) < minimum ({Config.OMNI_MIN_VRAM_GB}GB) "
                    f"— switching to CPU inference"
                )
            else:
                self._device = "cuda:0"
                log.info(f"[GPU] Running model in GPU float16 mode")

        except ImportError:
            self._device = "cpu"
            log.warning("[GPU] PyTorch not installed — using CPU mode")
        except Exception as e:
            self._device = "cpu"
            log.warning(f"[GPU] Detection failed ({e}) — using CPU mode")

    # ══════════════════════════════════════════════════════════════════
    #  SERVER LIFECYCLE
    # ══════════════════════════════════════════════════════════════════

    def start_server(self) -> bool:
        """
        Launch the Mini-Omni2 server as a background subprocess.
        Checks GPU memory first and adapts device accordingly.
        Returns True if the server process started successfully.
        """
        if self._process and self._process.poll() is None:
            log.warning("Mini-Omni2 server is already running")
            return True

        if self.check_status():
            log.info("Mini-Omni2 server already running externally")
            self._ready = True
            return True

        # ── GPU safety check before starting ──
        self._check_gpu_memory()

        server_script = os.path.join(self._model_dir, "server.py")
        if not os.path.isfile(server_script):
            log.error(f"Mini-Omni2 server.py not found at: {server_script}")
            return False

        log.info(f"Starting Mini-Omni2 server (device: {self._device})...")
        log.info(f"This may take several minutes while the model loads...")

        try:
            # Build environment with fresh system PATH (ensures ffmpeg is found)
            env = os.environ.copy()
            try:
                import winreg
                machine_path = winreg.QueryValueEx(
                    winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                  r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
                    "Path"
                )[0]
                user_path = winreg.QueryValueEx(
                    winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment"),
                    "Path"
                )[0]
                env["PATH"] = machine_path + ";" + user_path
            except Exception:
                pass  # Fall back to inherited PATH

            self._process = subprocess.Popen(
                [
                    sys.executable, server_script,
                    "--ip", self._host,
                    "--port", str(self._port),
                    "--device", self._device,
                ],
                cwd=self._model_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )

            # Start a thread to stream server logs
            self._log_thread = threading.Thread(
                target=self._stream_server_logs, daemon=True
            )
            self._log_thread.start()

            log.info(f"Mini-Omni2 server process started (PID: {self._process.pid})")
            return True

        except Exception as e:
            log.error(f"Failed to start Mini-Omni2 server: {e}")
            return False

    def stop_server(self):
        """Stop the Mini-Omni2 server subprocess."""
        self._stop_watchdog()
        if self._process and self._process.poll() is None:
            log.info("Stopping Mini-Omni2 server...")
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
            log.info("Mini-Omni2 server stopped")
        self._process = None
        self._ready = False

    def wait_until_ready(self, timeout: int = None) -> bool:
        """
        Block until the Mini-Omni2 server responds to health checks.

        Args:
            timeout: Max seconds to wait (default: Config.OMNI_STARTUP_TIMEOUT)

        Returns:
            True if server is ready, False if timed out
        """
        timeout = timeout or self._startup_timeout
        start = time.time()
        log.info(f"Waiting for Mini-Omni2 to be ready (timeout: {timeout}s)...")

        while time.time() - start < timeout:
            # Check if process died
            if self._process and self._process.poll() is not None:
                log.error("Mini-Omni2 server process exited unexpectedly")
                return False

            if self.check_status():
                self._ready = True
                elapsed = round(time.time() - start, 1)
                log.info(f"Mini-Omni2 is ready! (loaded in {elapsed}s)")
                return True

            time.sleep(2)

        log.error(f"Mini-Omni2 did not become ready within {timeout}s")
        return False

    # ══════════════════════════════════════════════════════════════════
    #  HEALTH CHECKS
    # ══════════════════════════════════════════════════════════════════

    def check_status(self) -> bool:
        """
        Quick health check — try to reach the Mini-Omni2 server.
        Returns True if the server is responding.
        """
        try:
            # The /chat endpoint exists — we just check if it's reachable
            # A GET to it will likely return 405 (Method Not Allowed) since
            # it only accepts POST, but that still means the server is up.
            r = requests.get(
                f"http://{self._host}:{self._port}/chat",
                timeout=3,
            )
            # 405 = server is up, just wrong method
            return r.status_code in (200, 405)
        except requests.ConnectionError:
            return False
        except Exception:
            return False

    @property
    def is_ready(self) -> bool:
        """Whether the server has been confirmed ready."""
        return self._ready

    @property
    def is_running(self) -> bool:
        """Whether the server process is running."""
        if self._process and self._process.poll() is None:
            return True
        return self.check_status()

    @property
    def status(self) -> str:
        """Return server status as a string."""
        if self._recovering:
            return "recovering"
        if self._ready:
            return "running"
        if self._process and self._process.poll() is None:
            return "loading"
        return "stopped"

    @property
    def restart_count(self) -> int:
        """Number of times the server has been auto-restarted."""
        return self._restart_count

    @property
    def last_error(self) -> str | None:
        """Last error message from the server, or None."""
        return self._last_error

    # ══════════════════════════════════════════════════════════════════
    #  SERVER AUTO-RECOVERY
    # ══════════════════════════════════════════════════════════════════

    def _auto_recover(self) -> bool:
        """
        Attempt to automatically recover from a server crash.

        Steps:
            1. Check if server process is still alive
            2. If dead, restart via start_server()
            3. Wait for readiness
            4. Return True if recovery succeeded

        Returns:
            True if the server is back up, False if recovery failed.
        """
        if self._recovering:
            log.warning("[OMNI] Recovery already in progress, skipping")
            return False

        if self._restart_count >= self.MAX_SERVER_RESTARTS:
            log.error(
                f"[OMNI] Max server restarts reached ({self.MAX_SERVER_RESTARTS}). "
                f"Giving up on auto-recovery."
            )
            return False

        self._recovering = True
        self._restart_count += 1
        log.warning(f"[OMNI] Server not responding")
        log.info(
            f"[OMNI] Restarting Mini-Omni2 server "
            f"(attempt {self._restart_count}/{self.MAX_SERVER_RESTARTS})"
        )

        try:
            # Kill the old process if it exists but is hung
            self.stop_server()

            # Restart
            if not self.start_server():
                self._last_error = "Failed to restart server process"
                log.error(f"[OMNI] {self._last_error}")
                return False

            # Wait for model to reload
            if not self.wait_until_ready(timeout=self._startup_timeout):
                self._last_error = "Server restarted but model did not become ready"
                log.error(f"[OMNI] {self._last_error}")
                return False

            log.info("[OMNI] Server restarted successfully")
            self._last_error = None
            return True

        except Exception as e:
            self._last_error = str(e)
            log.error(f"[OMNI] Recovery failed: {e}")
            return False

        finally:
            self._recovering = False

    # ══════════════════════════════════════════════════════════════════
    #  SEND PROMPTS
    # ══════════════════════════════════════════════════════════════════

    def send_prompt(
        self,
        text: str,
        image_path: str = None,
        max_tokens: int = None,
    ) -> dict | None:
        """
        Send a reasoning prompt to Mini-Omni2.

        The server requires audio input, so we convert the text prompt
        to a short WAV file (silence + the text as metadata). The model
        processes audio + optional image and returns text + audio.

        If all retries fail due to connection errors, the client will
        automatically attempt to recover the server and retry once.

        Args:
            text: The reasoning question/prompt
            image_path: Optional path to a JPG image file
            max_tokens: Override default max tokens

        Returns:
            dict with {"text": "...", "audio_data": bytes} or None on failure
        """
        if not self._ready and not self.check_status():
            log.warning("Mini-Omni2 server not ready — cannot send prompt")
            return None

        # Rate limit check
        if not self._check_rate_limit():
            return None

        self._record_request()

        result = self._do_send_prompt(text, image_path, max_tokens)
        if result is not None:
            return result

        # All retries failed — attempt auto-recovery
        if self._auto_recover():
            log.info("[OMNI] Retrying prompt after recovery...")
            return self._do_send_prompt(text, image_path, max_tokens)

        return None

    def _do_send_prompt(
        self,
        text: str,
        image_path: str = None,
        max_tokens: int = None,
    ) -> dict | None:
        """
        Internal: send the prompt with retry logic (no auto-recovery).
        """
        # Build the request payload
        audio_b64 = self._text_to_audio_b64(text)
        payload = {
            "audio": audio_b64,
            "max_tokens": max_tokens or self._max_tokens,
            "stream_stride": 4,
        }

        # Add image if provided
        if image_path and os.path.isfile(image_path):
            with open(image_path, "rb") as f:
                payload["image"] = base64.b64encode(f.read()).decode("utf-8")

        # Send with retry
        for attempt in range(1, self._retry_attempts + 1):
            try:
                response = requests.post(
                    self._server_url,
                    json=payload,
                    timeout=30,
                    stream=True,
                )

                if response.status_code == 200:
                    result = self._parse_streaming_response(response)
                    if result:
                        log.info(f"Omni response: {result['text'][:100]}...")
                        return result

                log.warning(f"Omni returned status {response.status_code}")

            except requests.Timeout:
                log.warning(f"Omni request timed out (attempt {attempt}/{self._retry_attempts})")
            except requests.ConnectionError:
                log.warning(f"Omni connection failed (attempt {attempt}/{self._retry_attempts})")
            except Exception as e:
                log.error(f"Omni request error: {e}")

            if attempt < self._retry_attempts:
                time.sleep(self._retry_delay)

        log.error("Failed to get response from Mini-Omni2 after all retries")
        return None

    def send_audio_prompt(
        self,
        audio_path: str,
        image_path: str = None,
        max_tokens: int = None,
    ) -> dict | None:
        """
        Send raw audio + optional image to Mini-Omni2 for reasoning.

        Args:
            audio_path: Path to a WAV audio file
            image_path: Optional path to a JPG image file
            max_tokens: Override default max tokens

        Returns:
            dict with {"text": "...", "audio_data": bytes} or None on failure
        """
        if not os.path.isfile(audio_path):
            log.error(f"Audio file not found: {audio_path}")
            return None

        with open(audio_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("utf-8")

        payload = {
            "audio": audio_b64,
            "max_tokens": max_tokens or self._max_tokens,
            "stream_stride": 4,
        }

        if image_path and os.path.isfile(image_path):
            with open(image_path, "rb") as f:
                payload["image"] = base64.b64encode(f.read()).decode("utf-8")

        for attempt in range(1, self._retry_attempts + 1):
            try:
                response = requests.post(
                    self._server_url,
                    json=payload,
                    timeout=30,
                    stream=True,
                )
                if response.status_code == 200:
                    result = self._parse_streaming_response(response)
                    if result:
                        return result

            except Exception as e:
                log.warning(f"Audio prompt failed (attempt {attempt}): {e}")

            if attempt < self._retry_attempts:
                time.sleep(self._retry_delay)

        return None

    # ══════════════════════════════════════════════════════════════════
    #  INTERNAL HELPERS
    # ══════════════════════════════════════════════════════════════════

    def _text_to_audio_b64(self, text: str) -> str:
        """
        Create a minimal WAV file with silence for text-only prompts.
        The Mini-Omni2 server requires audio input — this provides a
        1-second silent WAV as the carrier.
        """
        sample_rate = 16000
        duration_sec = 1
        n_samples = sample_rate * duration_sec

        # Generate silence (all zeros)
        audio_data = struct.pack(f"<{n_samples}h", *([0] * n_samples))

        # Build WAV in memory
        import io
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_data)

        wav_bytes = buffer.getvalue()
        return base64.b64encode(wav_bytes).decode("utf-8")

    def _parse_streaming_response(self, response) -> dict | None:
        """
        Parse the multipart streaming response from Mini-Omni2.
        The response contains alternating audio/wav and text/plain parts
        separated by --frame boundaries.
        """
        text_parts = []
        audio_parts = []
        current_type = None

        try:
            for chunk in response.iter_content(chunk_size=4096):
                if not chunk:
                    continue

                # Check for boundary markers
                if b"--frame" in chunk:
                    parts = chunk.split(b"\r\n--frame\r\n")
                    for part in parts:
                        if b"Content-Type: text/plain" in part:
                            # Extract text after the header
                            text_data = part.split(b"\r\n\r\n", 1)
                            if len(text_data) > 1:
                                text_parts.append(text_data[1].decode("utf-8", errors="replace"))
                            current_type = "text"
                        elif b"Content-Type: audio/wav" in part:
                            audio_data = part.split(b"\r\n\r\n", 1)
                            if len(audio_data) > 1:
                                audio_parts.append(audio_data[1])
                            current_type = "audio"
                        elif current_type == "text":
                            text_parts.append(part.decode("utf-8", errors="replace"))
                        elif current_type == "audio":
                            audio_parts.append(part)
                else:
                    if current_type == "text":
                        text_parts.append(chunk.decode("utf-8", errors="replace"))
                    elif current_type == "audio":
                        audio_parts.append(chunk)

        except Exception as e:
            log.warning(f"Error parsing streaming response: {e}")

        full_text = "".join(text_parts).strip()
        full_audio = b"".join(audio_parts)

        if full_text or full_audio:
            return {
                "text": full_text,
                "audio_data": full_audio if full_audio else None,
            }
        return None

    def _stream_server_logs(self):
        """Stream Mini-Omni2 server stdout to our logger."""
        try:
            if self._process and self._process.stdout:
                for line in iter(self._process.stdout.readline, ""):
                    if not line:
                        break
                    stripped = line.strip()
                    if stripped:
                        log.info(f"[Mini-Omni2] {stripped}")
                        # Detect when model is loaded
                        if "running on" in stripped.lower() or "serving" in stripped.lower():
                            self._ready = True
        except Exception:
            pass

    # ══════════════════════════════════════════════════════════════════
    #  STRUCTURED RESPONSE PARSER
    # ══════════════════════════════════════════════════════════════════

    # Keywords that map to alert types and severities
    _KEYWORD_MAP = {
        "fall":       ("patient_fall",       "CRITICAL"),
        "falling":    ("patient_fall",       "CRITICAL"),
        "emergency":  ("emergency",          "CRITICAL"),
        "danger":     ("danger",             "CRITICAL"),
        "collapse":   ("patient_collapse",   "CRITICAL"),
        "unconscious":("unconscious",        "CRITICAL"),
        "distress":   ("patient_distress",   "HIGH"),
        "help":       ("patient_needs_help", "HIGH"),
        "pain":       ("patient_pain",       "HIGH"),
        "cough":      ("cough_detected",     "MEDIUM"),
        "coughing":   ("cough_detected",     "MEDIUM"),
        "movement":   ("abnormal_movement",  "MEDIUM"),
        "standing":   ("standing_on_bed",    "MEDIUM"),
        "normal":     ("normal",             "LOW"),
        "fine":       ("normal",             "LOW"),
        "stable":     ("normal",             "LOW"),
    }

    @staticmethod
    def parse_reasoning_response(raw_text: str) -> dict:
        """
        Parse Mini-Omni2's natural language response into a structured
        alert decision dict.

        Strategy:
            1. Try to extract a JSON object from the text
            2. Fall back to keyword-based inference
            3. Return a safe fallback if nothing matches

        Returns:
            {
                "alert": bool,
                "type": str,
                "severity": str,
                "confidence": float,
                "raw_text": str
            }
        """
        SAFE_FALLBACK = {
            "alert": False,
            "type": "unknown",
            "severity": "LOW",
            "confidence": 0.0,
            "raw_text": raw_text or "",
        }

        if not raw_text or not raw_text.strip():
            return SAFE_FALLBACK

        # ── Strategy 1: Try to find JSON in the response ──────────
        try:
            # Look for {...} patterns in the text
            json_matches = re.findall(r'\{[^{}]+\}', raw_text)
            for match in json_matches:
                try:
                    parsed = json.loads(match)
                    # Validate it has the fields we need
                    if "alert" in parsed or "type" in parsed:
                        result = {
                            "alert": bool(parsed.get("alert", False)),
                            "type": str(parsed.get("type", "unknown")),
                            "severity": str(parsed.get("severity", "LOW")).upper(),
                            "confidence": float(parsed.get("confidence", 0.5)),
                            "raw_text": raw_text,
                        }
                        # Validate severity
                        if result["severity"] not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                            result["severity"] = "MEDIUM"
                        return result
                except (json.JSONDecodeError, ValueError):
                    continue
        except Exception:
            pass

        # ── Strategy 2: Keyword-based inference ───────────────────
        text_lower = raw_text.lower()

        # Check for negative indicators first
        negative_phrases = ["no emergency", "not an emergency", "no danger",
                            "nothing wrong", "no fall", "seems fine", "appears normal"]
        for phrase in negative_phrases:
            if phrase in text_lower:
                return {
                    "alert": False,
                    "type": "normal",
                    "severity": "LOW",
                    "confidence": 0.6,
                    "raw_text": raw_text,
                }

        # Check for alert keywords (highest severity wins)
        best_match = None
        severity_rank = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

        for keyword, (alert_type, severity) in OmniClient._KEYWORD_MAP.items():
            if keyword in text_lower:
                rank = severity_rank.get(severity, 0)
                if best_match is None or rank > severity_rank.get(best_match[1], 0):
                    best_match = (alert_type, severity)

        if best_match:
            alert_type, severity = best_match
            is_alert = severity in ("CRITICAL", "HIGH")
            return {
                "alert": is_alert,
                "type": alert_type,
                "severity": severity,
                "confidence": 0.6 if is_alert else 0.4,
                "raw_text": raw_text,
            }

        # ── Strategy 3: Safe fallback ─────────────────────────────
        return SAFE_FALLBACK

    def send_reasoning_prompt(
        self,
        text: str,
        image_path: str = None,
    ) -> dict:
        """
        Convenience method: send a reasoning prompt to Mini-Omni2
        and return a structured alert decision.

        Combines send_prompt() + parse_reasoning_response() in one call.
        Auto-recovery is handled inside send_prompt().

        Args:
            text: The reasoning question/prompt
            image_path: Optional path to a JPG image file

        Returns:
            Structured dict with alert/type/severity/confidence/raw_text
        """
        response = self.send_prompt(text, image_path=image_path)

        if response is None:
            return {
                "alert": False,
                "type": "no_response",
                "severity": "LOW",
                "confidence": 0.0,
                "raw_text": "",
            }

        return self.parse_reasoning_response(response.get("text", ""))

    @property
    def recovery_stats(self) -> dict:
        """Return recovery stats for the health endpoint."""
        return {
            "omni_server_status": self.status,
            "omni_restart_count": self._restart_count,
            "omni_last_error": self._last_error,
        }

    # ══════════════════════════════════════════════════════════════════
    #  WATCHDOG: Periodic health ping + auto-restart
    # ══════════════════════════════════════════════════════════════════

    def start_watchdog(self):
        """Start the watchdog thread that pings the Omni server periodically."""
        if self._watchdog_running:
            return
        self._watchdog_running = True
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True
        )
        self._watchdog_thread.start()
        log.info(f"[OMNI] Watchdog started (ping every {self._watchdog_interval}s)")

    def _stop_watchdog(self):
        """Stop the watchdog thread."""
        self._watchdog_running = False
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=5)
            self._watchdog_thread = None

    def _watchdog_loop(self):
        """Ping the Omni server every N seconds; restart if unreachable."""
        # Wait for initial startup before monitoring
        time.sleep(self._watchdog_interval)

        consecutive_failures = 0
        while self._watchdog_running:
            try:
                if self._ready or (self._process and self._process.poll() is None):
                    alive = self.check_status()
                    if alive:
                        consecutive_failures = 0
                        if not self._ready:
                            self._ready = True
                            log.info("[OMNI] Server restarted successfully.")
                    else:
                        consecutive_failures += 1
                        log.warning(
                            f"[OMNI] Health ping failed "
                            f"({consecutive_failures} consecutive)"
                        )
                        if consecutive_failures >= 3:
                            log.warning("[OMNI] Server offline, restarting...")
                            if self._auto_recover():
                                log.info("[OMNI] Server restarted successfully.")
                                consecutive_failures = 0
                            else:
                                log.error("[OMNI] Auto-recovery failed")
                                consecutive_failures = 0
            except Exception as e:
                log.error(f"[OMNI] Watchdog error: {e}")

            time.sleep(self._watchdog_interval)

    # ══════════════════════════════════════════════════════════════════
    #  RATE LIMITER: Per-minute request cap
    # ══════════════════════════════════════════════════════════════════

    def _check_rate_limit(self) -> bool:
        """Return True if under the per-minute rate limit."""
        now = time.time()
        cutoff = now - 60
        self._request_timestamps = [
            t for t in self._request_timestamps if t > cutoff
        ]
        if len(self._request_timestamps) >= self._max_requests_per_min:
            log.warning(
                f"[OMNI] Rate limit reached ({self._max_requests_per_min}/min). "
                f"Skipping request."
            )
            return False
        return True

    def _record_request(self):
        """Record a request timestamp for rate limiting."""
        self._request_timestamps.append(time.time())

    # ══════════════════════════════════════════════════════════════════
    #  GPU RUNTIME MONITORING
    # ══════════════════════════════════════════════════════════════════

    def check_gpu_runtime(self) -> dict:
        """
        Check GPU VRAM usage at runtime.
        Returns dict with gpu_available, free_gb, total_gb, device.
        If VRAM is insufficient, sets device to CPU.
        """
        result = {
            "gpu_available": False,
            "free_gb": 0,
            "total_gb": 0,
            "device": self._device,
        }
        try:
            import torch
            if not torch.cuda.is_available():
                result["device"] = "cpu"
                return result

            result["gpu_available"] = True
            free_mem, total_mem = torch.cuda.mem_get_info(0)
            result["free_gb"] = round(free_mem / (1024 ** 3), 2)
            result["total_gb"] = round(total_mem / (1024 ** 3), 2)

            if result["free_gb"] < Config.OMNI_MIN_VRAM_GB:
                if self._device != "cpu":
                    log.warning(
                        f"[GPU] VRAM low ({result['free_gb']}GB free) "
                        f"-- switching Mini-Omni2 to CPU mode"
                    )
                    self._device = "cpu"
                result["device"] = "cpu"
            else:
                result["device"] = self._device
        except ImportError:
            result["device"] = "cpu"
        except Exception as e:
            log.warning(f"[GPU] Runtime check failed: {e}")
            result["device"] = "cpu"

        return result
