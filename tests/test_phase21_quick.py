# Phase 2.1 quick verification - ASCII-safe for Windows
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

print("\n--- 1. CORE DEPS ---")
check("PyTorch", lambda: __import__("torch").__version__)
check("CUDA", lambda: __import__("torch").cuda.is_available())
try:
    import torch
    if torch.cuda.is_available():
        check("GPU", lambda: torch.cuda.get_device_name(0))
    else:
        check("GPU", lambda: "N/A (CPU)")
except:
    pass
check("Flask", lambda: __import__("flask").__version__)
check("Librosa", lambda: __import__("librosa").__version__)

for m in ["soundfile","fire","snac"]:
    check(m, lambda mod=m: (__import__(mod), "OK")[1])

print("\n--- 2. OMNI CLIENT ---")
from ai_engine.omni_client import OmniClient
from utils.config import Config
check("OmniClient import", lambda: "OK")
check("OMNI_URL", lambda: Config.OMNI_URL)
check("OMNI_FORCE_CPU", lambda: Config.OMNI_FORCE_CPU)
check("OMNI_MIN_VRAM_GB", lambda: Config.OMNI_MIN_VRAM_GB)

print("\n--- 3. GPU SAFETY ---")
def t_gpu():
    c = OmniClient()
    c._check_gpu_memory()
    return f"device={c._device}"
check("GPU memory check", t_gpu)

def t_force_cpu():
    orig = Config.OMNI_FORCE_CPU
    Config.OMNI_FORCE_CPU = True
    c = OmniClient()
    c._check_gpu_memory()
    Config.OMNI_FORCE_CPU = orig
    assert c._device == "cpu"
    return "cpu (forced)"
check("Force-CPU", t_force_cpu)

print("\n--- 4. RESPONSE PARSER ---")
def t_json():
    r = OmniClient.parse_reasoning_response('Analysis: {"alert": true, "type": "patient_fall", "severity": "CRITICAL", "confidence": 0.92}')
    assert r["alert"] == True
    assert r["severity"] == "CRITICAL"
    return f"type={r['type']}, sev={r['severity']}"
check("JSON parse", t_json)

def t_keyword_fall():
    r = OmniClient.parse_reasoning_response("The patient has fallen from the bed.")
    assert r["alert"] == True
    assert r["severity"] == "CRITICAL"
    return f"type={r['type']}, sev={r['severity']}"
check("Keyword: fall", t_keyword_fall)

def t_keyword_cough():
    r = OmniClient.parse_reasoning_response("The patient is coughing repeatedly.")
    assert r["severity"] == "MEDIUM"
    return f"type={r['type']}, sev={r['severity']}"
check("Keyword: cough", t_keyword_cough)

def t_negative():
    r = OmniClient.parse_reasoning_response("The patient seems fine and is resting normally.")
    assert r["alert"] == False
    return f"alert={r['alert']}"
check("Negative phrase", t_negative)

def t_empty():
    r = OmniClient.parse_reasoning_response("")
    assert r["alert"] == False
    assert r["type"] == "unknown"
    return "fallback OK"
check("Empty fallback", t_empty)

def t_garbage():
    r = OmniClient.parse_reasoning_response("aslkdjf 123 !@#")
    assert r["alert"] == False
    return "fallback OK"
check("Garbage fallback", t_garbage)

def t_distress():
    r = OmniClient.parse_reasoning_response("The patient is in distress and needs help.")
    assert r["alert"] == True
    return f"type={r['type']}, sev={r['severity']}"
check("Keyword: distress", t_distress)

print("\n--- 5. MINI-OMNI2 REPO ---")
check("server.py", lambda: os.path.isfile("mini-omni2/server.py"))
check("inference.py", lambda: os.path.isfile("mini-omni2/inference.py"))

print(f"\n{'='*50}")
print(f"  Results: {passed} passed, {failed} failed")
print(f"{'='*50}")
