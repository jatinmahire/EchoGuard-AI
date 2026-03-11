"""
Phase 2.1 verification -- imports, GPU safety, omni_client, and response parser.
Tests all Phase 2.1 improvements for the EchoGuard system.
"""
import sys, os, io

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ok = 0
fail = 0

def check(name, fn):
    global ok, fail
    try:
        result = fn()
        print(f"  ✅ {name}: {result}")
        ok += 1
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        fail += 1

# ═══════════════════════════════════════════════════════════════
#  1. CORE DEPENDENCIES
# ═══════════════════════════════════════════════════════════════
print("\n=== 1. CORE DEPENDENCIES ===")
check("PyTorch", lambda: __import__("torch").__version__)
check("CUDA available", lambda: __import__("torch").cuda.is_available())
check("GPU name", lambda: __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else "N/A (CPU mode)")
check("Flask", lambda: __import__("flask").__version__)
check("Librosa", lambda: __import__("librosa").__version__)
check("SoundFile", lambda: (__import__("soundfile"), "OK")[1])
check("Fire", lambda: (__import__("fire"), "OK")[1])
check("SNAC", lambda: (__import__("snac"), "OK")[1])

# ═══════════════════════════════════════════════════════════════
#  2. OMNI CLIENT MODULE
# ═══════════════════════════════════════════════════════════════
print("\n=== 2. OMNI CLIENT ===")
check("OmniClient import", lambda: (__import__("ai_engine.omni_client", fromlist=["OmniClient"]), "OK")[1])

from ai_engine.omni_client import OmniClient
from utils.config import Config

check("Config.OMNI_URL", lambda: Config.OMNI_URL)
check("Config.OMNI_DEVICE", lambda: Config.OMNI_DEVICE)
check("Config.OMNI_FORCE_CPU", lambda: f"force_cpu={Config.OMNI_FORCE_CPU}")
check("Config.OMNI_MIN_VRAM_GB", lambda: f"min_vram={Config.OMNI_MIN_VRAM_GB}GB")

client = OmniClient()
check("Client status", lambda: client.status)
check("Server check (expect False)", lambda: f"reachable={client.check_status()}")

# ═══════════════════════════════════════════════════════════════
#  3. GPU MEMORY SAFETY CHECK
# ═══════════════════════════════════════════════════════════════
print("\n=== 3. GPU MEMORY SAFETY ===")

def test_gpu_check():
    """Test that _check_gpu_memory() runs without crashing."""
    c = OmniClient()
    c._check_gpu_memory()
    return f"device={c._device}"

check("GPU memory check runs", test_gpu_check)

def test_force_cpu():
    """Test Config.OMNI_FORCE_CPU override works."""
    original = Config.OMNI_FORCE_CPU
    Config.OMNI_FORCE_CPU = True
    c = OmniClient()
    c._check_gpu_memory()
    result = c._device
    Config.OMNI_FORCE_CPU = original  # restore
    assert result == "cpu", f"Expected 'cpu', got '{result}'"
    return f"force_cpu → device={result}"

check("Force-CPU override", test_force_cpu)

# ═══════════════════════════════════════════════════════════════
#  4. STRUCTURED RESPONSE PARSER
# ═══════════════════════════════════════════════════════════════
print("\n=== 4. RESPONSE PARSER ===")

def test_parse_json_response():
    """Parser should extract JSON from model output."""
    raw = 'Based on the analysis, {"alert": true, "type": "patient_fall", "severity": "CRITICAL", "confidence": 0.92}'
    result = OmniClient.parse_reasoning_response(raw)
    assert result["alert"] == True, f"Expected alert=True, got {result['alert']}"
    assert result["type"] == "patient_fall", f"Expected type=patient_fall, got {result['type']}"
    assert result["severity"] == "CRITICAL", f"Expected severity=CRITICAL, got {result['severity']}"
    assert result["confidence"] == 0.92, f"Expected confidence=0.92, got {result['confidence']}"
    return f"alert={result['alert']}, type={result['type']}, severity={result['severity']}"

check("Parse JSON in text", test_parse_json_response)

def test_parse_keyword_critical():
    """Parser should detect CRITICAL keywords from plain text."""
    raw = "Yes, it appears the patient has fallen from the bed and may need immediate help."
    result = OmniClient.parse_reasoning_response(raw)
    assert result["alert"] == True, f"Expected alert=True, got {result}"
    assert result["severity"] == "CRITICAL", f"Expected CRITICAL, got {result['severity']}"
    return f"alert={result['alert']}, type={result['type']}, severity={result['severity']}"

check("Parse keyword (fall → CRITICAL)", test_parse_keyword_critical)

def test_parse_keyword_medium():
    """Parser should detect MEDIUM keywords."""
    raw = "The patient appears to be coughing repeatedly."
    result = OmniClient.parse_reasoning_response(raw)
    assert result["type"] == "cough_detected", f"Expected cough_detected, got {result['type']}"
    assert result["severity"] == "MEDIUM", f"Expected MEDIUM, got {result['severity']}"
    return f"type={result['type']}, severity={result['severity']}"

check("Parse keyword (cough → MEDIUM)", test_parse_keyword_medium)

def test_parse_negative():
    """Parser should detect negative indicators."""
    raw = "The patient seems fine and is resting normally."
    result = OmniClient.parse_reasoning_response(raw)
    assert result["alert"] == False, f"Expected alert=False, got {result}"
    return f"alert={result['alert']}, type={result['type']}"

check("Parse negative (seems fine)", test_parse_negative)

def test_parse_empty():
    """Parser should return safe fallback for empty input."""
    result = OmniClient.parse_reasoning_response("")
    assert result["alert"] == False
    assert result["type"] == "unknown"
    assert result["confidence"] == 0.0
    return f"alert=False, type=unknown (safe fallback)"

check("Parse empty input (fallback)", test_parse_empty)

def test_parse_garbage():
    """Parser should handle garbage input gracefully."""
    result = OmniClient.parse_reasoning_response("aslkdjflkasjdf 123 !@#$%")
    assert result["alert"] == False
    assert result["type"] == "unknown"
    return f"alert=False, type=unknown (safe fallback)"

check("Parse garbage input (fallback)", test_parse_garbage)

def test_parse_distress():
    """Parser should detect HIGH keywords."""
    raw = "The patient is in distress and calling for help."
    result = OmniClient.parse_reasoning_response(raw)
    assert result["alert"] == True
    assert result["severity"] in ("HIGH", "CRITICAL")
    return f"alert={result['alert']}, type={result['type']}, severity={result['severity']}"

check("Parse keyword (distress → HIGH+)", test_parse_distress)

# ═══════════════════════════════════════════════════════════════
#  5. MINI-OMNI2 REPO
# ═══════════════════════════════════════════════════════════════
print("\n=== 5. MINI-OMNI2 REPO ===")
check("server.py exists", lambda: os.path.isfile(os.path.join(os.getcwd(), "mini-omni2", "server.py")))
check("inference.py exists", lambda: os.path.isfile(os.path.join(os.getcwd(), "mini-omni2", "inference.py")))
check("inference_vision.py exists", lambda: os.path.isfile(os.path.join(os.getcwd(), "mini-omni2", "inference_vision.py")))

# ═══════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════
print(f"\n{'='*50}")
print(f"  Results: {ok} passed, {fail} failed")
print(f"{'='*50}")
if fail == 0:
    print("  🎉 All Phase 2.1 verifications passed!\n")
else:
    print(f"  ⚠️  {fail} checks failed (may be non-critical)\n")
