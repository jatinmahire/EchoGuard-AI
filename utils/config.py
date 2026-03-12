"""
EchoGuard — Central Configuration
All system-wide settings live here. Import Config anywhere you need them.
"""


class Config:
    """Central configuration for the EchoGuard system."""

    # ── Bed / Location ───────────────────────────────────────────────
    BED_ID = 203

    # ── Server Settings ──────────────────────────────────────────────
    SERVER_HOST = "127.0.0.1"
    SERVER_PORT = 8000
    SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
    WS_URL = f"ws://{SERVER_HOST}:{SERVER_PORT}/ws"

    # ── AI Engine Settings ───────────────────────────────────────────
    # Audio pipeline
    AUDIO_SAMPLE_RATE = 16000        # 16 kHz for YAMNet
    AUDIO_WINDOW_SEC = 3             # Process 3-second audio windows
    AUDIO_STEP_SEC = 1.5             # 50% overlap (step = window / 2)
    AUDIO_CHANNELS = 1               # Mono audio
    AUDIO_CONFIDENCE_THRESHOLD = 0.5 # Minimum confidence to report audio event
    MIC_RECONNECT_DELAY = 5.0        # Seconds between mic reconnect attempts

    # Audio event cooldowns (seconds) -- suppress duplicate detections
    AUDIO_EVENT_COOLDOWNS = {
        "cough": 3,
        "repeated_cough": 5,
        "impact_sound": 5,
        "distress_voice": 5,
        "shouting": 4,
        "speech": 2,
    }

    # Vision pipeline
    VISION_FPS = 2                   # Analyze 2 frames per second (saves CPU)
    VISION_RESOLUTION = (640, 480)   # Camera resolution
    VISION_CONFIDENCE_THRESHOLD = 0.6

    # Camera event cooldowns (seconds) — suppress duplicate events
    CAMERA_EVENT_COOLDOWNS = {
        "possible_fall": 5,
        "patient_on_floor": 5,
        "standing_on_bed": 4,
        "abnormal_movement": 3,
        "patient_motion": 2,
        "bed_fall": 6,
    }

    # Camera reconnect settings
    CAMERA_MAX_FAILED_FRAMES = 10    # Reconnect after this many consecutive failures
    CAMERA_RECONNECT_DELAY = 3.0     # Seconds to wait before reconnecting

    # ── Decision Engine ──────────────────────────────────────────────
    MULTI_SIGNAL_WINDOW_SEC = 5      # Correlate audio + vision within 5s
    ALERT_COOLDOWN_SEC = 10          # Don't repeat same alert within 10s

    # ── Alert Severity Levels ────────────────────────────────────────
    SEVERITY_LOW = "low"
    SEVERITY_MEDIUM = "medium"
    SEVERITY_HIGH = "high"
    SEVERITY_CRITICAL = "critical"

    # ── Event Types ──────────────────────────────────────────────────
    AUDIO_EVENTS = ["cough", "impact_sound", "distress_voice", "shouting", "speech"]
    VISION_EVENTS = ["possible_fall", "patient_on_floor", "standing_on_bed", "abnormal_movement", "bed_fall"]

    # ── Bed Fall Detection ────────────────────────────────────────────
    BED_ZONE_TOP = 0.25              # bed starts at 25% from top
    BED_ZONE_BOTTOM = 0.65           # bed ends at 65% from top
    BED_FALL_VELOCITY = 15           # min downward px/frame to be bed fall
    BED_FALL_ASPECT_RATIO = 1.2      # width > height × this = fallen pose

    # ── Auto-Severity Mapping ────────────────────────────────────────
    # Maps event type → default severity level for auto-classification
    SEVERITY_MAP = {
        # Audio events
        "cough":            SEVERITY_LOW,
        "repeated_cough":   SEVERITY_MEDIUM,
        "speech":           SEVERITY_LOW,
        "impact_sound":     SEVERITY_HIGH,
        "distress_voice":   SEVERITY_HIGH,
        "shouting":         SEVERITY_HIGH,
        # Vision events
        "abnormal_movement": SEVERITY_MEDIUM,
        "standing_on_bed":   SEVERITY_MEDIUM,
        "bed_fall":          SEVERITY_CRITICAL,
        "possible_fall":     SEVERITY_CRITICAL,
        "patient_on_floor":  SEVERITY_CRITICAL,
        "patient_fall":      SEVERITY_CRITICAL,
        # Alert types
        "Fall Detected":             SEVERITY_CRITICAL,
        "Patient Distress + Fall":   SEVERITY_CRITICAL,
        "Patient Distress on Floor": SEVERITY_CRITICAL,
        "Patient Emergency":         SEVERITY_CRITICAL,
        "Patient Distress":          SEVERITY_HIGH,
        "Patient Agitation":         SEVERITY_HIGH,
        "Distress Voice Detected":   SEVERITY_HIGH,
        "Shouting Detected":         SEVERITY_HIGH,
        "Impact Sound Detected":     SEVERITY_MEDIUM,
        "Possible Fall Detected":    SEVERITY_HIGH,
        "Patient on Floor":          SEVERITY_HIGH,
        "Patient Standing on Bed":   SEVERITY_MEDIUM,
        "Patient Discomfort":        SEVERITY_MEDIUM,
        "Persistent Cough":          SEVERITY_LOW,
    }

    # ── Cough Training System ────────────────────────────────────────
    COUGH_TRAINING_SAMPLES_DIR = "cough_data"
    COUGH_MODEL_PATH = "models/cough_model.pkl"
    COUGH_MIN_SAMPLES = 10           # min total recordings before training
    COUGH_CONFIDENCE_THRESHOLD = 0.75
    PERSONAL_COUGH_COOLDOWN = 3      # seconds between personal cough alerts

    # ── Smarter Detection Thresholds ─────────────────────────────────
    SINGLE_SIGNAL_FALL_CONFIDENCE = 0.85   # vision-only fall needs high confidence
    COUGH_DB_HIGH_THRESHOLD = 70           # dB above = HIGH severity
    COUGH_DB_LOW_THRESHOLD = 50            # dB below = LOW severity
    # ── Temporal Filtering (false-alert reduction) ───────────────────
    STANDING_ON_BED_MIN_SEC = 3.0          # continuous seconds before alerting
    BED_EXIT_REQUIRE_EDGE_AND_MOTION = True
    DOOR_SLAM_REQUIRE_CORROBORATION = True
    PATIENT_WALKING_OUTSIDE_BED_SEC = 10.0 # seconds outside bed zone before alert
    # ── Mini-Omni2 Reasoning Engine ────────────────────────────────
    OMNI_HOST = "127.0.0.1"
    OMNI_PORT = 60808
    OMNI_URL = f"http://{OMNI_HOST}:{OMNI_PORT}/chat"
    OMNI_MODEL_DIR = "mini-omni2"    # relative to project root
    OMNI_STARTUP_TIMEOUT = 300       # seconds to wait for model loading (CPU needs longer)
    OMNI_DEVICE = "cpu"              # "cuda:0" or "cpu"
    OMNI_FORCE_CPU = True            # Override to force CPU mode
    OMNI_MIN_VRAM_GB = 3.5           # Minimum free VRAM required for GPU
    OMNI_MAX_TOKENS = 256            # max tokens for reasoning responses
    OMNI_RETRY_ATTEMPTS = 3
    OMNI_RETRY_DELAY = 2.0           # seconds between retries
    OMNI_REASONING_COOLDOWN = 4      # seconds between Mini-Omni2 inference calls
    OMNI_MAX_REQUESTS_PER_MIN = 15   # max Omni reasoning requests per minute
    OMNI_WATCHDOG_INTERVAL = 10      # seconds between Omni health pings

    # ── Evidence Snapshots ────────────────────────────────────────────
    SNAPSHOT_DIR = "data/snapshots"   # directory for camera evidence snapshots

    # ── Voice Assistant ───────────────────────────────────────────────
    VOICE_RESPONSE_COOLDOWN = 2.0    # seconds between AI responses
    MAX_CONVERSATION_RESPONSES = 20  # max AI replies per conversation

    # ── Event Queue ──────────────────────────────────────────────────
    EVENT_QUEUE_MAX_SIZE = 500       # Max events buffered before dropping

    # ── Dashboard ────────────────────────────────────────────────────
    WEBAPP_DIR = "webapp"
    # ── Debug Mode ───────────────────────────────────────────────
    DEBUG_MODE = True                # Print live system status to console
    DEBUG_STATUS_INTERVAL = 5        # seconds between debug status prints
    # ── Logging ──────────────────────────────────────────────────────
    LOG_LEVEL = "INFO"
    LOG_TO_FILE = False
    LOG_FILE = "echoguard.log"
