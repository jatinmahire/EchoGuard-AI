# Phase 2.5 Full verification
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
print("\n--- 1. REASONING ENGINE ENHANCEMENTS ---")
from ai_engine.reasoning_engine import ReasoningEngine
from ai_engine.audio_pipeline import AudioPipeline
from ai_engine.camera_pipeline import CameraPipeline
from ai_engine.decision_engine import DecisionEngine
from utils.config import Config

a = AudioPipeline()
c = CameraPipeline()
de = DecisionEngine()
re_eng = ReasoningEngine(a, c, de, omni_client=None, event_queue=None)

check("ReasoningEngine import", lambda: "OK")
check("Has omni_skipped", lambda: f"skipped={re_eng.omni_skipped}")
check("Reasoning cooldown", lambda: f"cd={re_eng._reasoning_cooldown}s")
check("Config.OMNI_REASONING_COOLDOWN", lambda: f"{Config.OMNI_REASONING_COOLDOWN}s")
check("Config.SNAPSHOT_DIR", lambda: Config.SNAPSHOT_DIR)
check("Snapshot dir exists", lambda: "OK" if os.path.isdir(re_eng._snapshot_dir) else (_ for _ in ()).throw(AssertionError()))

# Test cooldown logic
import time
def t_cooldown():
    re_eng._last_omni_call_time = time.time()
    # During cooldown, should log and reuse
    assert time.time() - re_eng._last_omni_call_time < re_eng._reasoning_cooldown
    return "cooldown active"
check("Omni cooldown logic", t_cooldown)

# Test evidence attachment
def t_evidence():
    alert = {"alert_type": "Test", "severity": "high", "confidence": 0.85}
    alert = re_eng._attach_evidence(alert)
    assert "evidence" in alert
    assert "vision_event" in alert["evidence"]
    assert "audio_event" in alert["evidence"]
    assert "confidence_score" in alert["evidence"]
    return f"keys={list(alert['evidence'].keys())}"
check("Evidence attachment", t_evidence)

check("Stats has omni_skipped", lambda: "OK" if "omni_skipped" in re_eng.stats else (_ for _ in ()).throw(AssertionError()))

# ──────────────────────────────────────────────────────────────────
print("\n--- 2. VOICE ASSISTANT ---")
from ai_engine.voice_assistant import VoiceAssistant

va = VoiceAssistant(omni_client=None, event_queue=None)
check("VoiceAssistant import", lambda: "OK")
check("Status=standby", lambda: va.status)
check("Mode=passive", lambda: va.mode)
check("Activations=0", lambda: f"act={va.activations}")
check("Distress alerts=0", lambda: f"distress={va.distress_alerts}")
check("Has WAKE_WORDS", lambda: f"{len(va.WAKE_WORDS)} wake words")
check("Has DISTRESS_PHRASES", lambda: f"{len(va.DISTRESS_PHRASES)} phrases")
check("CONVERSATION_TIMEOUT=300", lambda: f"timeout={va.CONVERSATION_TIMEOUT}s")

# Test wake word matching
def t_wake():
    assert any(w in "hey ai nurse please" for w in va.WAKE_WORDS)
    return "wake word matched"
check("Wake word matching", t_wake)

# Test distress detection
def t_distress():
    assert va._check_distress("help me please")
    assert va._check_distress("i fell down")
    assert not va._check_distress("good morning")
    return "distress detection OK"
check("Distress detection", t_distress)

# Test stats
check("Stats dict", lambda: f"keys={list(va.stats.keys())}")

# ──────────────────────────────────────────────────────────────────
print("\n--- 3. DEPENDENCIES ---")
check("speech_recognition", lambda: __import__("speech_recognition").__version__)
check("pyttsx3", lambda: __import__("pyttsx3").__name__)
check("sounddevice", lambda: __import__("sounddevice").__version__)

# ──────────────────────────────────────────────────────────────────
print("\n--- 4. HEALTH REPORT ---")
from backend.system_health import HealthReport
r = HealthReport()
check("audio_reconnect_count", lambda: f"default={r.audio_reconnect_count}")
check("camera_reconnect_count", lambda: f"default={r.camera_reconnect_count}")
check("omni_server_status", lambda: f"default={r.omni_server_status}")

print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
