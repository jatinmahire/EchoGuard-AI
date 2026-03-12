"""
EchoGuard — Decision Engine (Smart Multi-Signal Detection)
Fuses audio and vision signals to confirm patient events and reduce false alarms.

Multi-signal confirmation logic:
    - BOTH audio + vision agree → HIGH confidence (CRITICAL for fall+impact)
    - Vision-only fall → requires confidence ≥ 0.85 (not 0.7)
    - Personal cough model → decibel-based severity
    - Cooldown timer prevents duplicate alerts
"""

import time
from datetime import datetime
from collections import defaultdict
from utils.logger import get_logger
from utils.config import Config

log = get_logger("ENGINE")


class DecisionEngine:
    """
    Multi-signal fusion engine that correlates audio and vision events
    to produce confirmed alerts with smarter thresholds.

    Key improvements:
        - Fall detection requires audio confirmation (impact/distress)
        - Vision-only fall needs ≥85% confidence
        - Personal cough + movement = combined alert
        - Decibel-based cough severity
    """

    def __init__(self):
        self.signal_window = Config.MULTI_SIGNAL_WINDOW_SEC
        self.cooldown = Config.ALERT_COOLDOWN_SEC
        self._last_alert_time = 0
        self._last_alert_type = None

        # ── Temporal event buffers (false-alert reduction) ───────
        self._event_first_seen = defaultdict(float)   # event_type -> first-seen timestamp
        self._event_last_seen = defaultdict(float)    # event_type -> last-seen timestamp

        log.info("DecisionEngine initialized (smart multi-signal mode)")

    # ── Event Correlation Rules ──────────────────────────────────
    # Maps (audio_event, vision_event) pairs to confirmed alerts
    CORRELATION_RULES = {
        # (audio_event, vision_event) → (alert_type, severity)
        ("impact_sound", "possible_fall"):     ("Fall Detected", Config.SEVERITY_CRITICAL),
        ("impact_sound", "patient_on_floor"):  ("Fall Detected", Config.SEVERITY_CRITICAL),
        ("distress_voice", "possible_fall"):   ("Patient Distress + Fall", Config.SEVERITY_CRITICAL),
        ("distress_voice", "patient_on_floor"):("Patient Distress on Floor", Config.SEVERITY_CRITICAL),
        ("shouting", "possible_fall"):         ("Patient Emergency", Config.SEVERITY_CRITICAL),
        ("cough", "abnormal_movement"):        ("Patient Discomfort", Config.SEVERITY_MEDIUM),
        ("distress_voice", "abnormal_movement"):("Patient Distress", Config.SEVERITY_HIGH),
        ("shouting", "abnormal_movement"):     ("Patient Agitation", Config.SEVERITY_HIGH),

        # Personal cough correlations
        ("personal_cough", "abnormal_movement"):("Patient Cough Distress", Config.SEVERITY_HIGH),
        ("personal_cough", "possible_fall"):    ("Coughing + Fall Risk", Config.SEVERITY_CRITICAL),
        ("personal_cough", "patient_on_floor"): ("Coughing Patient on Floor", Config.SEVERITY_CRITICAL),

        # Bed fall correlations
        ("impact_sound", "bed_fall"):           ("Patient Fell From Bed", Config.SEVERITY_CRITICAL),
        ("distress_voice", "bed_fall"):         ("Patient Distress + Bed Fall", Config.SEVERITY_CRITICAL),
        ("shouting", "bed_fall"):               ("Patient Emergency - Bed Fall", Config.SEVERITY_CRITICAL),
        ("cough", "bed_fall"):                  ("Patient Fell From Bed (Coughing)", Config.SEVERITY_CRITICAL),
        ("personal_cough", "bed_fall"):         ("Patient Fell From Bed (Coughing)", Config.SEVERITY_CRITICAL),
    }

    # Single-signal alerts — higher threshold for falls
    SINGLE_SIGNAL_ALERTS = {
        # audio-only alerts (always allowed)
        "distress_voice": ("Distress Voice Detected", Config.SEVERITY_HIGH),
        "shouting":       ("Shouting Detected", Config.SEVERITY_HIGH),
        "impact_sound":   ("Impact Sound Detected", Config.SEVERITY_MEDIUM),
        "cough":          ("Persistent Cough", Config.SEVERITY_LOW),
        "personal_cough": ("Personal Cough Detected", Config.SEVERITY_MEDIUM),
        # vision-only alerts — fall requires higher confidence
        "standing_on_bed":  ("Patient Standing on Bed", Config.SEVERITY_MEDIUM),
    }

    # Vision events that need EXTRA high confidence when alone
    VISION_HIGH_CONFIDENCE_EVENTS = {
        "possible_fall", "patient_on_floor", "bed_fall",
    }

    def analyze(self, audio_event: dict = None, vision_event: dict = None) -> dict | None:
        """
        Analyze audio and/or vision events to produce a confirmed alert.

        Smart logic:
            1. Temporal filtering for noisy event types
            2. Multi-signal correlation (strongest, preferred for falls)
            3. Single-signal with adjusted thresholds
            4. Vision-only fall requires ≥85% confidence
            5. Personal cough uses decibel-based severity
        """
        if audio_event is None and vision_event is None:
            return None

        # ── 0. Temporal / corroboration filters ──────────────────
        if vision_event and not self._passes_temporal_filter(vision_event, audio_event):
            return None

        audio_type = audio_event.get("event") if audio_event else None
        vision_type = vision_event.get("event") if vision_event else None

        audio_conf = audio_event.get("confidence", 0) if audio_event else 0
        vision_conf = vision_event.get("confidence", 0) if vision_event else 0

        alert = None

        # ── 1. Try multi-signal correlation (strongest) ──────────
        if audio_type and vision_type:
            key = (audio_type, vision_type)
            if key in self.CORRELATION_RULES:
                alert_type, severity = self.CORRELATION_RULES[key]
                combined_confidence = (audio_conf + vision_conf) / 2
                alert = {
                    "alert_type": alert_type,
                    "severity": severity,
                    "confidence": round(combined_confidence, 2),
                    "source": "multi_signal",
                    "audio_event": audio_type,
                    "vision_event": vision_type,
                    "bed_id": Config.BED_ID,
                    "timestamp": datetime.now().isoformat(),
                }
                log.info(f"Multi-signal match: {audio_type} + {vision_type} → {alert_type}")

        # ── 2. Single-signal with smart thresholds ───────────────
        if alert is None:
            event_type = audio_type or vision_type
            confidence = audio_conf or vision_conf
            source = "audio" if audio_type else "vision"

            # Vision-only fall events need HIGHER confidence
            if (event_type in self.VISION_HIGH_CONFIDENCE_EVENTS
                    and source == "vision"
                    and confidence < Config.SINGLE_SIGNAL_FALL_CONFIDENCE):
                log.info(
                    f"Vision-only {event_type} suppressed "
                    f"(conf={confidence:.2f} < {Config.SINGLE_SIGNAL_FALL_CONFIDENCE})"
                )
                return None

            # Vision-only fall at high confidence → still alert but HIGH not CRITICAL
            if (event_type in self.VISION_HIGH_CONFIDENCE_EVENTS
                    and source == "vision"
                    and confidence >= Config.SINGLE_SIGNAL_FALL_CONFIDENCE):
                alert = {
                    "alert_type": f"Possible {event_type.replace('_', ' ').title()}",
                    "severity": Config.SEVERITY_HIGH,  # HIGH not CRITICAL without audio
                    "confidence": round(confidence, 2),
                    "source": "vision",
                    "bed_id": Config.BED_ID,
                    "timestamp": datetime.now().isoformat(),
                }
                log.info(f"Vision-only alert (high conf): {event_type} → {alert['alert_type']}")

            # Standard single-signal
            elif event_type in self.SINGLE_SIGNAL_ALERTS and confidence >= 0.7:
                alert_type, severity = self.SINGLE_SIGNAL_ALERTS[event_type]

                # Personal cough: use decibel-based severity
                if event_type == "personal_cough" and audio_event:
                    db_level = audio_event.get("db_level", 0)
                    severity = self._db_to_severity(db_level)
                    alert_type = f"Cough Detected ({db_level:.0f} dB)"

                alert = {
                    "alert_type": alert_type,
                    "severity": severity,
                    "confidence": round(confidence, 2),
                    "source": source,
                    "bed_id": Config.BED_ID,
                    "timestamp": datetime.now().isoformat(),
                }
                log.info(f"Single-signal alert: {event_type} → {alert_type}")

        # ── 3. Apply cooldown ────────────────────────────────────
        if alert and not self._check_cooldown(alert.get("alert_type")):
            log.info(f"Alert suppressed (cooldown): {alert['alert_type']}")
            return None

        if alert:
            self._last_alert_time = time.time()
            self._last_alert_type = alert["alert_type"]
            log.warning(f"🚨 CONFIRMED: {alert['alert_type']} — {alert['severity']} "
                        f"(confidence: {alert['confidence']})")

        return alert

    # ── Helpers ───────────────────────────────────────────────────

    def _db_to_severity(self, db_level: float) -> str:
        """Convert decibel level to alert severity."""
        if db_level >= Config.COUGH_DB_HIGH_THRESHOLD:
            return Config.SEVERITY_HIGH
        elif db_level >= Config.COUGH_DB_LOW_THRESHOLD:
            return Config.SEVERITY_MEDIUM
        else:
            return Config.SEVERITY_LOW

    def _check_cooldown(self, alert_type: str) -> bool:
        """Returns True if enough time has passed since last alert of same type."""
        if self._last_alert_type != alert_type:
            return True
        elapsed = time.time() - self._last_alert_time
        return elapsed >= self.cooldown

    # ── Temporal / Corroboration Filtering ────────────────────────

    def _passes_temporal_filter(self, vision_event: dict, audio_event: dict | None) -> bool:
        """
        Apply temporal-smoothing and corroboration rules to reduce
        false alerts for noisy event types.

        Returns True if the event should proceed to alert generation.
        """
        etype = vision_event.get("event", "")
        now = time.time()

        # -- standing_on_bed: require continuous detection > 3 s --
        if etype == "standing_on_bed":
            if etype not in self._event_first_seen or \
               now - self._event_last_seen.get(etype, 0) > 2.0:
                self._event_first_seen[etype] = now
            self._event_last_seen[etype] = now
            duration = now - self._event_first_seen[etype]
            if duration < Config.STANDING_ON_BED_MIN_SEC:
                log.info(f"[FILTER] standing_on_bed suppressed (duration {duration:.1f}s < {Config.STANDING_ON_BED_MIN_SEC}s)")
                return False

        # -- bed_exit: require edge proximity AND downward motion / floor zone --
        if etype == "bed_exit":
            details = vision_event.get("details", {})
            has_edge = details.get("near_bed_edge", False)
            has_motion = details.get("downward_motion", False) or details.get("floor_zone", False)
            if not (has_edge and has_motion):
                log.info("[FILTER] bed_exit suppressed (missing edge + motion/floor evidence)")
                return False

        # -- door_slam (audio): require corroborating impact_sound or abnormal_movement --
        if audio_event and audio_event.get("event") == "door_slam":
            has_corroboration = (
                (vision_event and vision_event.get("event") in {"abnormal_movement", "impact_sound"}) or
                (audio_event.get("corroborated", False))
            )
            if not has_corroboration:
                log.info("[FILTER] door_slam suppressed (no corroboration)")
                return False

        # -- patient_walking: only alert if outside bed zone > 10 s --
        if etype == "patient_walking":
            if etype not in self._event_first_seen or \
               now - self._event_last_seen.get(etype, 0) > 2.0:
                self._event_first_seen[etype] = now
            self._event_last_seen[etype] = now
            duration = now - self._event_first_seen[etype]
            if duration < Config.PATIENT_WALKING_OUTSIDE_BED_SEC:
                log.info(f"[FILTER] patient_walking suppressed (duration {duration:.1f}s < {Config.PATIENT_WALKING_OUTSIDE_BED_SEC}s)")
                return False

        return True

    @property
    def status(self) -> str:
        return "running"
