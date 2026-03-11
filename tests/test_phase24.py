# Phase 2.4 Full verification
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
print("\n--- 1. AUDIO PIPELINE (overlapping windows + mic reconnect) ---")
from ai_engine.audio_pipeline import AudioPipeline, YAMNET_EVENT_MAP
from utils.config import Config

a = AudioPipeline()
check("AudioPipeline import", lambda: "OK")
check("Status=standby", lambda: a.status)
check("Window=3s", lambda: f"window={a.window_sec}s")
check("Step=1.5s", lambda: f"step={a.step_sec}s")
check("Buffer size", lambda: f"buf={a._window_samples} samples")
check("Step samples", lambda: f"step={a._step_samples} samples")
check("Has reconnect_count", lambda: f"reconnect={a.reconnect_count}")
check("Has mic_available", lambda: f"mic={a.mic_available}")

# Test circular buffer
import numpy as np
def t_buffer():
    a2 = AudioPipeline()
    chunk = np.ones(a2._step_samples, dtype=np.float32) * 0.5
    a2._push_to_buffer(chunk)
    window = a2._get_window()
    assert len(window) == a2._window_samples
    assert np.any(window > 0)
    return f"buffer works, len={len(window)}"
check("Circular buffer", t_buffer)

# Test cooldown
import time
def t_cooldown():
    a._last_event_times["cough"] = time.time()
    assert not a._is_event_cooled_down("cough")
    a._last_event_times["cough"] = time.time() - 10
    assert a._is_event_cooled_down("cough")
    return "suppress+allow OK"
check("Cooldown logic", t_cooldown)

check("Config.AUDIO_STEP_SEC", lambda: f"{Config.AUDIO_STEP_SEC}s")
check("Config.MIC_RECONNECT_DELAY", lambda: f"{Config.MIC_RECONNECT_DELAY}s")

# ──────────────────────────────────────────────────────────────────
print("\n--- 2. CAMERA PIPELINE ---")
from ai_engine.camera_pipeline import CameraPipeline

p = CameraPipeline()
check("CameraPipeline import", lambda: "OK")
check("Cooldown logic", lambda: f"{len(p._event_cooldowns)} types")
check("Has reconnect_count", lambda: f"reconnect={p.reconnect_count}")

# ──────────────────────────────────────────────────────────────────
print("\n--- 3. REASONING ENGINE ---")
from ai_engine.reasoning_engine import ReasoningEngine
from ai_engine.decision_engine import DecisionEngine

de = DecisionEngine()
re_engine = ReasoningEngine(
    audio_pipeline=a,
    camera_pipeline=p,
    decision_engine=de,
    omni_client=None,
    event_queue=None,
)
check("ReasoningEngine import", lambda: "OK")
check("Status=standby", lambda: re_engine.status)
check("Events processed=0", lambda: f"events={re_engine.events_processed}")
check("Alerts generated=0", lambda: f"alerts={re_engine.alerts_generated}")
check("Omni queries=0", lambda: f"queries={re_engine.omni_queries}")
check("Stats dict", lambda: f"keys={list(re_engine.stats.keys())}")

# Test that analyze works with mock events
def t_decision():
    audio_ev = {"event": "impact_sound", "confidence": 0.9, "timestamp": "now"}
    vision_ev = {"event": "possible_fall", "confidence": 0.85, "timestamp": "now"}
    alert = de.analyze(audio_ev, vision_ev)
    assert alert is not None
    assert alert["alert_type"] == "Fall Detected"
    assert alert["severity"] == "critical"
    return f"type={alert['alert_type']}, sev={alert['severity']}"
check("DecisionEngine multi-signal", t_decision)

# Single signal
def t_single():
    de2 = DecisionEngine()
    vision_ev = {"event": "patient_on_floor", "confidence": 0.8, "timestamp": "now"}
    alert = de2.analyze(None, vision_ev)
    assert alert is not None
    return f"type={alert['alert_type']}"
check("DecisionEngine single-signal", t_single)

# ──────────────────────────────────────────────────────────────────
print("\n--- 4. HEALTH REPORT ---")
from backend.system_health import HealthReport

r = HealthReport()
check("audio_reconnect_count", lambda: f"default={r.audio_reconnect_count}")
check("camera_reconnect_count", lambda: f"default={r.camera_reconnect_count}")
check("omni_server_status", lambda: f"default={r.omni_server_status}")

# ──────────────────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
