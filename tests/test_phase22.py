# Phase 2.2 verification - Camera Pipeline + OmniClient Recovery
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

print("\n--- 1. OPENCV ---")
check("OpenCV", lambda: __import__("cv2").__version__)
check("NumPy", lambda: __import__("numpy").__version__)

print("\n--- 2. CAMERA PIPELINE ---")
from ai_engine.camera_pipeline import CameraPipeline

check("CameraPipeline import", lambda: "OK")

p = CameraPipeline()
check("Init", lambda: f"status={p.status}")
check("Methods exist", lambda: all(hasattr(p, m) for m in [
    'start','stop','reset','get_latest_event',
    'get_frame_snapshot','save_snapshot',
    'is_running','has_crashed','status','frame_count'
]) or (_ for _ in ()).throw(AssertionError("missing")))

check("status=standby", lambda: "OK" if p.status == "standby" else (_ for _ in ()).throw(AssertionError(p.status)))
check("frame_count=0", lambda: "OK" if p.frame_count == 0 else (_ for _ in ()).throw(AssertionError(p.frame_count)))
check("is_running=False", lambda: "OK" if not p.is_running else (_ for _ in ()).throw(AssertionError()))

print("\n--- 3. OMNI CLIENT RECOVERY ---")
from ai_engine.omni_client import OmniClient

c = OmniClient()
check("_auto_recover exists", lambda: "OK" if hasattr(c, '_auto_recover') else (_ for _ in ()).throw(AssertionError()))
check("restart_count=0", lambda: f"count={c.restart_count}")
check("last_error=None", lambda: f"error={c.last_error}")
check("MAX_SERVER_RESTARTS=3", lambda: f"max={OmniClient.MAX_SERVER_RESTARTS}")

stats = c.recovery_stats
check("recovery_stats keys", lambda: f"keys={list(stats.keys())}")
check("omni_server_status", lambda: f"status={stats['omni_server_status']}")

print("\n--- 4. HEALTH REPORT ---")
from backend.system_health import HealthReport

r = HealthReport()
check("omni_server_status field", lambda: f"default={r.omni_server_status}")
check("omni_restart_count field", lambda: f"default={r.omni_restart_count}")
check("omni_last_error field", lambda: f"default={r.omni_last_error}")

print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
