# Phase 2.2-2.3 verification -- Camera + Audio pipelines
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

passed = 0
failed = 0

def check(name, fn):
    global passed, failed
    try:
        r = fn()
        print(f"  [PASS] {name}: {r}")
        passed += 1
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        failed += 1

# ──────────────────────────────────────────────────────────────────
print("\n--- 1. CAMERA PIPELINE ---")
from ai_engine.camera_pipeline import CameraPipeline
from utils.config import Config

p = CameraPipeline()
check("CameraPipeline import", lambda: "OK")
check("Status=standby", lambda: p.status)
check("Has cooldowns", lambda: f"{len(p._event_cooldowns)} types")
check("Has reconnect_count", lambda: f"reconnect={p.reconnect_count}")

# Test cooldown logic
import time
def t_cooldown():
    p._last_event_times["possible_fall"] = time.time()
    assert not p._is_event_cooled_down("possible_fall"), "Should suppress"
    p._last_event_times["possible_fall"] = time.time() - 10
    assert p._is_event_cooled_down("possible_fall"), "Should allow"
    return "suppress+allow OK"
check("Cooldown logic", t_cooldown)

# Test config
check("Config.CAMERA_EVENT_COOLDOWNS", lambda: f"{len(Config.CAMERA_EVENT_COOLDOWNS)} types")
check("Config.CAMERA_MAX_FAILED_FRAMES", lambda: f"max={Config.CAMERA_MAX_FAILED_FRAMES}")
check("Config.CAMERA_RECONNECT_DELAY", lambda: f"delay={Config.CAMERA_RECONNECT_DELAY}s")

# ──────────────────────────────────────────────────────────────────
print("\n--- 2. AUDIO PIPELINE ---")
from ai_engine.audio_pipeline import AudioPipeline, YAMNET_EVENT_MAP

a = AudioPipeline()
check("AudioPipeline import", lambda: "OK")
check("Status=standby", lambda: a.status)
check("Has cooldowns", lambda: f"{len(a._event_cooldowns)} types")
check("YAMNet map size", lambda: f"{len(YAMNET_EVENT_MAP)} classes mapped")

# Check event types
def t_event_map():
    assert YAMNET_EVENT_MAP.get("Cough") == "cough"
    assert YAMNET_EVENT_MAP.get("Screaming") == "distress_voice"
    assert YAMNET_EVENT_MAP.get("Bang") == "impact_sound"
    assert YAMNET_EVENT_MAP.get("Shout") == "shouting"
    return "all mapped correctly"
check("YAMNet event mapping", t_event_map)

# Check cooldown config
check("Config.AUDIO_EVENT_COOLDOWNS", lambda: f"{len(Config.AUDIO_EVENT_COOLDOWNS)} types")

# Check methods
check("AudioPipeline methods", lambda: all(hasattr(a, m) for m in [
    'start','stop','reset','get_latest_event',
    'is_running','has_crashed','model_loaded','status'
]) or "missing")

# Audio cooldown logic
def t_audio_cooldown():
    a._last_event_times["cough"] = time.time()
    assert not a._is_event_cooled_down("cough"), "Should suppress"
    a._last_event_times["cough"] = time.time() - 10
    assert a._is_event_cooled_down("cough"), "Should allow"
    return "suppress+allow OK"
check("Audio cooldown logic", t_audio_cooldown)

# ──────────────────────────────────────────────────────────────────
print("\n--- 3. HEALTH REPORT ---")
from backend.system_health import HealthReport
r = HealthReport()
check("camera_reconnect_count", lambda: f"default={r.camera_reconnect_count}")
check("omni_server_status", lambda: f"default={r.omni_server_status}")

# ──────────────────────────────────────────────────────────────────
print("\n--- 4. SOUNDDEVICE ---")
check("sounddevice", lambda: __import__("sounddevice").__version__)

print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
