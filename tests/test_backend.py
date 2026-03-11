"""
EchoGuard — Backend Test Script
Tests all API endpoints + WebSocket to verify the backend is fully functional.

Usage:
    1. Start the server first: uvicorn backend.server:app --port 8000
    2. Run this script:        python tests/test_backend.py

All tests should print ✅ PASS.
"""

import sys
import os
import json
import time
import asyncio
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
import websockets

BASE_URL = "http://127.0.0.1:8000"
WS_URL = "ws://127.0.0.1:8000/ws"

passed = 0
failed = 0


def test(name, condition, detail=""):
    global passed, failed
    if condition:
        print(f"  ✅ {name}")
        passed += 1
    else:
        print(f"  ❌ {name} — {detail}")
        failed += 1


def test_status_endpoint():
    """Test GET /status returns valid system status."""
    print("\n🔍 Testing GET /status")
    r = requests.get(f"{BASE_URL}/status")
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Has 'status' field", "status" in data)
    test("Status is 'running'", data.get("status") == "running")
    test("Has audio_pipeline", "audio_pipeline" in data)
    test("Has vision_pipeline", "vision_pipeline" in data)
    test("Has decision_engine", "decision_engine" in data)
    test("Has connected_dashboards", "connected_dashboards" in data)
    test("Has total_alerts", "total_alerts" in data)
    test("Has uptime_seconds", "uptime_seconds" in data)


def test_audio_event():
    """Test POST /event/audio accepts and stores events."""
    print("\n🔍 Testing POST /event/audio")
    payload = {"event": "cough", "confidence": 0.85}
    r = requests.post(f"{BASE_URL}/event/audio", json=payload)
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Status is 'received'", data.get("status") == "received")
    test("Echoes event data", data.get("event", {}).get("event") == "cough")
    test("Has timestamp", data.get("event", {}).get("timestamp") is not None)

    # Test with invalid confidence
    r2 = requests.post(f"{BASE_URL}/event/audio", json={"event": "test", "confidence": 1.5})
    test("Rejects confidence > 1.0", r2.status_code == 422)


def test_vision_event():
    """Test POST /event/vision accepts and stores events."""
    print("\n🔍 Testing POST /event/vision")
    payload = {"event": "possible_fall", "confidence": 0.92}
    r = requests.post(f"{BASE_URL}/event/vision", json=payload)
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Status is 'received'", data.get("status") == "received")
    test("Echoes event data", data.get("event", {}).get("event") == "possible_fall")


def test_alert_endpoint():
    """Test POST /alert accepts confirmed alerts."""
    print("\n🔍 Testing POST /alert")
    payload = {
        "alert_type": "Fall Detected",
        "severity": "critical",
        "confidence": 0.95,
        "source": "test_script",
    }
    r = requests.post(f"{BASE_URL}/alert", json=payload)
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Status is 'alert_received'", data.get("status") == "alert_received")
    test("Alert type matches", data.get("alert", {}).get("alert_type") == "Fall Detected")
    test("Severity matches", data.get("alert", {}).get("severity") == "critical")


def test_pipeline_status():
    """Test POST /pipeline/status updates pipeline states."""
    print("\n🔍 Testing POST /pipeline/status")
    payload = {"audio": "running", "vision": "running", "decision_engine": "running"}
    r = requests.post(f"{BASE_URL}/pipeline/status", json=payload)
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Status updated", data.get("status") == "updated")
    test("Audio is running", data.get("pipelines", {}).get("audio") == "running")
    test("Vision is running", data.get("pipelines", {}).get("vision") == "running")

    # Verify status reflects the update
    r2 = requests.get(f"{BASE_URL}/status")
    data2 = r2.json()
    test("GET /status reflects audio", data2.get("audio_pipeline") == "running")
    test("GET /status reflects vision", data2.get("vision_pipeline") == "running")


def test_events_endpoint():
    """Test GET /events returns stored events."""
    print("\n🔍 Testing GET /events")
    r = requests.get(f"{BASE_URL}/events")
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Has events array", "events" in data)
    test("Events not empty", len(data["events"]) > 0)


def test_alerts_endpoint():
    """Test GET /alerts returns stored alerts."""
    print("\n🔍 Testing GET /alerts")
    r = requests.get(f"{BASE_URL}/alerts")
    data = r.json()
    test("Returns 200", r.status_code == 200)
    test("Has alerts array", "alerts" in data)
    test("Alerts not empty", len(data["alerts"]) > 0)


async def test_websocket():
    """Test WebSocket connection and message broadcasting."""
    print("\n🔍 Testing WebSocket /ws")
    try:
        async with websockets.connect(WS_URL) as ws:
            test("WebSocket connects", True)

            # Send ping
            await ws.send("ping")
            response = await asyncio.wait_for(ws.recv(), timeout=5)
            data = json.loads(response)
            test("Ping returns pong", data.get("type") == "pong")

            # Send an alert via REST and check WebSocket receives it
            def send_test_alert():
                time.sleep(0.3)
                requests.post(f"{BASE_URL}/alert", json={
                    "alert_type": "WebSocket Test",
                    "severity": "low",
                    "confidence": 0.5,
                })

            threading.Thread(target=send_test_alert, daemon=True).start()
            ws_msg = await asyncio.wait_for(ws.recv(), timeout=5)
            ws_data = json.loads(ws_msg)
            test("WS receives broadcast", ws_data.get("type") == "alert")
            test("WS alert data present", ws_data.get("data", {}).get("alert_type") == "WebSocket Test")

    except Exception as e:
        test("WebSocket connects", False, str(e))


def test_dashboard_served():
    """Test that the dashboard HTML is served at root."""
    print("\n🔍 Testing Dashboard Serving")
    r = requests.get(f"{BASE_URL}/")
    test("Returns 200", r.status_code == 200)
    test("Returns HTML", "text/html" in r.headers.get("content-type", ""))
    test("Contains EchoGuard", "EchoGuard" in r.text)


# ══════════════════════════════════════════════════════════════════
#  RUN ALL TESTS
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 56)
    print("  EchoGuard Backend Test Suite")
    print("=" * 56)

    try:
        requests.get(f"{BASE_URL}/status", timeout=2)
    except requests.ConnectionError:
        print("\n❌ Server is not running! Start it first:")
        print("   uvicorn backend.server:app --port 8000")
        sys.exit(1)

    test_status_endpoint()
    test_audio_event()
    test_vision_event()
    test_alert_endpoint()
    test_pipeline_status()
    test_events_endpoint()
    test_alerts_endpoint()
    test_dashboard_served()
    asyncio.run(test_websocket())

    print("\n" + "=" * 56)
    print(f"  Results: {passed} passed, {failed} failed")
    print("=" * 56)

    if failed > 0:
        sys.exit(1)
    else:
        print("\n  🎉 All tests passed!\n")
