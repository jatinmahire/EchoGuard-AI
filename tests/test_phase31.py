# Phase 3.1 Verification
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
print("\n--- 1. AI CONTROLLER ---")
from ai_engine.ai_controller import AIController, PipelineSupervisor

ctrl = AIController()
check("AIController import", lambda: "OK")
check("Has audio_pipeline", lambda: ctrl.audio_pipeline.__class__.__name__)
check("Has camera_pipeline", lambda: ctrl.camera_pipeline.__class__.__name__)
check("Has decision_engine", lambda: ctrl.decision_engine.__class__.__name__)
check("Has reasoning_engine", lambda: ctrl.reasoning_engine.__class__.__name__)
check("Has voice_assistant", lambda: ctrl.voice_assistant.__class__.__name__)
check("Has omni_client", lambda: ctrl.omni_client.__class__.__name__)
check("Has supervisor", lambda: ctrl.supervisor.__class__.__name__)
check("Recovery stats", lambda: f"keys={list(ctrl.recovery_stats.keys())}")
check("Stats dict", lambda: f"keys={list(ctrl.stats.keys())}")

# ──────────────────────────────────────────────────────────────────
print("\n--- 2. MAIN.PY IMPORTS ---")
# Simulate main.py imports
from utils.config import Config
from utils.logger import get_logger
from utils.event_sender import wait_for_server
check("Config import", lambda: "OK")
check("Logger import", lambda: "OK")
check("Event sender import", lambda: "OK")

# ──────────────────────────────────────────────────────────────────
print("\n--- 3. PIPELINE SUPERVISOR ---")
from ai_engine.audio_pipeline import AudioPipeline
from ai_engine.camera_pipeline import CameraPipeline

a = AudioPipeline()
c = CameraPipeline()
sup = PipelineSupervisor(
    pipelines={"audio": a, "vision": c},
    check_interval=2.0, cooldown=5.0, max_restarts=5,
)
check("PipelineSupervisor import", lambda: "OK")
check("Recovery stats", lambda: f"keys={list(sup.recovery_stats.keys())}")

# ──────────────────────────────────────────────────────────────────
print("\n--- 4. EVENT SENDER ---")
from utils.event_sender import send_alert, send_audio_event, send_vision_event, send_pipeline_status
check("send_alert", lambda: "function" if callable(send_alert) else "FAIL")
check("send_audio_event", lambda: "function" if callable(send_audio_event) else "FAIL")
check("send_vision_event", lambda: "function" if callable(send_vision_event) else "FAIL")
check("send_pipeline_status", lambda: "function" if callable(send_pipeline_status) else "FAIL")

# ──────────────────────────────────────────────────────────────────
print("\n--- 5. OMNI RECOVERY STATS ---")
check("OmniClient recovery_stats", lambda: f"keys={list(ctrl.omni_client.recovery_stats.keys())}")
check("OmniClient status", lambda: ctrl.omni_client.status)

print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
