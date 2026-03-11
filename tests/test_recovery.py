"""Verify pipeline recovery features: crash tracking, health reporting."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import requests

BASE = "http://127.0.0.1:8000"
ok = 0
fail = 0

def check(name, cond, detail=""):
    global ok, fail
    if cond:
        print(f"  ✅ {name}")
        ok += 1
    else:
        print(f"  ❌ {name} — {detail}")
        fail += 1

# ── 1. Health endpoint has recovery fields ──
print("\n=== 1. RECOVERY FIELDS IN /health ===")
r = requests.get(f"{BASE}/health")
h = r.json()
check("Has audio_restart_count", "audio_restart_count" in h, h.keys())
check("Has vision_restart_count", "vision_restart_count" in h, h.keys())
check("Has audio_last_error", "audio_last_error" in h, h.keys())
check("Has vision_last_error", "vision_last_error" in h, h.keys())
check("audio_restart_count = 0", h.get("audio_restart_count") == 0)
check("vision_restart_count = 0", h.get("vision_restart_count") == 0)
check("audio_last_error = None", h.get("audio_last_error") is None)
check("vision_last_error = None", h.get("vision_last_error") is None)

# ── 2. Pipeline crash detection ──
print("\n=== 2. PIPELINE CRASH DETECTION ===")
from ai_engine.audio_pipeline import AudioPipeline
from ai_engine.camera_pipeline import CameraPipeline

audio = AudioPipeline()
camera = CameraPipeline()

check("Audio status = standby", audio.status == "standby")
check("Camera status = standby", camera.status == "standby")
check("Audio not crashed", not audio.has_crashed)
check("Camera not crashed", not camera.has_crashed)

audio.start()
camera.start()
time.sleep(0.5)
check("Audio status = running", audio.status == "running")
check("Camera status = running", camera.status == "running")

audio.stop()
camera.stop()
check("Audio status after stop = standby", audio.status == "standby")

# ── 3. Pipeline reset & restart count ──
print("\n=== 3. RESET & RESTART COUNT ===")
check("Audio restart_count = 0 initially", audio.restart_count == 0)
audio.reset()
check("Audio restart_count = 1 after reset", audio.restart_count == 1)
audio.reset()
check("Audio restart_count = 2 after 2nd reset", audio.restart_count == 2)

audio.start()
check("Audio running after reset+start", audio.is_running)
audio.stop()

# ── 4. Simulated crash detection ──
print("\n=== 4. SIMULATED CRASH ===")
audio2 = AudioPipeline()
audio2._crashed = True
audio2._error = "test crash"
audio2._running = False
check("Crashed pipeline status = error", audio2.status == "error")
check("has_crashed = True", audio2.has_crashed)
check("last_error captured", audio2.last_error == "test crash")

# ── 5. Supervisor class ──
print("\n=== 5. SUPERVISOR CLASS ===")
from main import PipelineSupervisor

audio3 = AudioPipeline()
camera3 = CameraPipeline()
supervisor = PipelineSupervisor(audio3, camera3, max_restarts=3, cooldown=0.5)
check("recovery_stats has audio_restart_count", "audio_restart_count" in supervisor.recovery_stats)
check("recovery_stats has vision_restart_count", "vision_restart_count" in supervisor.recovery_stats)
check("recovery_stats has audio_last_error", "audio_last_error" in supervisor.recovery_stats)
check("recovery_stats has vision_last_error", "vision_last_error" in supervisor.recovery_stats)

# ── 6. Existing tests still pass ──
print("\n=== 6. EXISTING ENDPOINTS STILL WORK ===")
r1 = requests.post(f"{BASE}/event/audio", json={"event": "cough", "confidence": 0.7})
check("Audio event still works", r1.json().get("status") == "queued")
r2 = requests.get(f"{BASE}/status")
check("Status endpoint works", r2.status_code == 200)
r3 = requests.get(f"{BASE}/health")
check("Health endpoint works", r3.status_code == 200)

print(f"\n{'='*50}")
print(f"  Results: {ok} passed, {fail} failed")
print(f"{'='*50}")
if fail == 0:
    print("  🎉 All pipeline recovery tests passed!\n")
else:
    sys.exit(1)
