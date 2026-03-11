"""Quick verification of backend enhancements: queue, health, severity."""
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

print("\n=== 1. EVENT QUEUE ===")
r = requests.post(f"{BASE}/event/audio", json={"event": "cough", "confidence": 0.85})
d = r.json()
check("Audio event queued", d.get("status") == "queued", d)

r2 = requests.post(f"{BASE}/event/vision", json={"event": "possible_fall", "confidence": 0.9})
d2 = r2.json()
check("Vision event queued", d2.get("status") == "queued", d2)

time.sleep(1)  # let queue worker process

print("\n=== 2. AUTO SEVERITY ===")
r3 = requests.post(f"{BASE}/event/audio", json={"event": "cough", "confidence": 0.7})
d3 = r3.json()
check("Cough → low", d3.get("severity") == "low", d3.get("severity"))

r4 = requests.post(f"{BASE}/event/audio", json={"event": "distress_voice", "confidence": 0.9})
d4 = r4.json()
check("Distress → high", d4.get("severity") == "high", d4.get("severity"))

r5 = requests.post(f"{BASE}/event/vision", json={"event": "possible_fall", "confidence": 0.88})
d5 = r5.json()
check("Fall → critical", d5.get("severity") == "critical", d5.get("severity"))

r6 = requests.post(f"{BASE}/alert", json={"alert_type": "Fall Detected", "confidence": 0.95})
d6 = r6.json()
check("Alert auto-severity", d6.get("alert", {}).get("severity") == "critical", d6.get("alert", {}).get("severity"))

time.sleep(0.5)

print("\n=== 3. HEALTH ENDPOINT ===")
r7 = requests.get(f"{BASE}/health")
h = r7.json()
check("Returns 200", r7.status_code == 200)
check("Has server_status", h.get("server_status") == "running")
check("Has uptime", h.get("uptime_seconds", 0) > 0)
check("Audio count > 0", h.get("audio_events_received", 0) > 0)
check("Vision count > 0", h.get("vision_events_received", 0) > 0)
check("Alert count > 0", h.get("alerts_generated", 0) > 0)
check("Has dashboards", "connected_dashboards" in h)
check("Has queue stats", "queue_total_processed" in h)
check("Queue processed > 0", h.get("queue_total_processed", 0) > 0)
check("Has audio pipeline", "audio_pipeline_status" in h)
check("Has vision pipeline", "vision_pipeline_status" in h)
check("Has version", h.get("version") == "1.0.0")

print(f"\n{'='*50}")
print(f"  Results: {ok} passed, {fail} failed")
print(f"{'='*50}")
if fail == 0:
    print("  🎉 All enhancement tests passed!\n")
else:
    sys.exit(1)
