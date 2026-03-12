# 🛠️ EchoGuard — Complete Local Setup Guide

A step-by-step guide to set up and run the entire EchoGuard AI Patient Monitoring System on your local machine from scratch.

---

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Step 1 — Clone the Repository](#step-1--clone-the-repository)
3. [Step 2 — Python Environment Setup](#step-2--python-environment-setup)
4. [Step 3 — Install Python Dependencies](#step-3--install-python-dependencies)
5. [Step 4 — Install FFmpeg](#step-4--install-ffmpeg)
6. [Step 5 — Download Mini-Omni2 Model Checkpoints](#step-5--download-mini-omni2-model-checkpoints)
7. [Step 6 — Configure Environment Variables](#step-6--configure-environment-variables)
8. [Step 7 — Verify Hardware](#step-7--verify-hardware)
9. [Step 8 — Run the System](#step-8--run-the-system)
10. [Step 9 — Open the Dashboard](#step-9--open-the-dashboard)
11. [Step 10 — Test with Demo Mode](#step-10--test-with-demo-mode)
12. [Project Structure Overview](#project-structure-overview)
13. [Common Issues & Fixes](#common-issues--fixes)
14. [Next Steps](#next-steps)

---

## System Requirements

### Hardware

| Component | Minimum | Recommended |
|---|---|---|
| **CPU** | 4 cores | 8+ cores (Intel i5/i7 or AMD Ryzen 5/7) |
| **RAM** | 8 GB | 16 GB (Mini-Omni2 loads ~3.5 GB into memory) |
| **Disk Space** | 5 GB free | 10 GB free |
| **Webcam** | Any USB or built-in | 720p+ resolution |
| **Microphone** | Any USB or built-in | Dedicated mic for better audio classification |
| **GPU** | Not required | NVIDIA GPU with 3.5+ GB VRAM (optional, for faster inference) |

### Software

| Software | Version | Required? | Purpose |
|---|---|---|---|
| **Python** | 3.10+ (tested on 3.13.1) | ✅ Yes | Runtime for all backend and AI code |
| **pip** | Latest | ✅ Yes | Python package manager |
| **Git** | Any recent | ✅ Yes | Clone the repository |
| **FFmpeg** | Any recent | ✅ Yes | Audio processing |
| **Web Browser** | Chrome/Firefox/Edge | ✅ Yes | View the nursing dashboard |
| **NVIDIA CUDA** | 11.8+ | ❌ Optional | GPU acceleration for Mini-Omni2 |

### Operating System

| OS | Status | Notes |
|---|---|---|
| **Windows 10/11** | ✅ Fully tested | Primary development platform |
| **macOS** | ✅ Compatible | May need `brew install portaudio` for audio |
| **Linux (Ubuntu 22+)** | ✅ Compatible | May need `sudo apt install portaudio19-dev` |

---

## Step 1 — Clone the Repository

```bash
git clone https://github.com/loop-hackathon/genztech.git
cd genztech
```

Verify you're in the project root:

```bash
ls main.py         # Should exist
ls requirements.txt # Should exist
ls webapp/          # Should exist
```

---

## Step 2 — Python Environment Setup

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.\venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### Verify Python Version

```bash
python --version
# Expected: Python 3.10+ (tested on 3.13.1)
```

> **Tip:** If you have multiple Python versions, use `python3` or specify the full path.

---

## Step 3 — Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages:

| Package | Version | Purpose |
|---|---|---|
| `fastapi` | 0.115.0 | Web framework + REST API |
| `uvicorn[standard]` | 0.30.6 | ASGI server |
| `requests` | 2.32.3 | HTTP client (AI engine → backend) |
| `pydantic` | 2.9.0 | Data validation |
| `sounddevice` | ≥0.4.6 | Microphone audio capture |
| `numpy` | ≥1.24.0 | Numerical processing |
| `tensorflow` | ≥2.14.0 | YAMNet audio classification model |
| `tensorflow-hub` | ≥0.15.0 | YAMNet model loading |
| `opencv-python` | ≥4.8.0 | Computer vision pipeline |

### If You Encounter Errors

**setuptools error with Python 3.13+:**
```bash
pip install setuptools --upgrade
pip install -r requirements.txt
```

**PortAudio error (macOS):**
```bash
brew install portaudio
pip install sounddevice
```

**PortAudio error (Linux):**
```bash
sudo apt install portaudio19-dev
pip install sounddevice
```

---

## Step 4 — Install FFmpeg

FFmpeg is required for audio processing in the voice assistant pipeline.

### Windows (winget)

```powershell
winget install Gyan.FFmpeg
```

Then refresh your terminal or restart PowerShell.

### Windows (Chocolatey)

```powershell
choco install ffmpeg
```

### macOS (Homebrew)

```bash
brew install ffmpeg
```

### Linux (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install ffmpeg
```

### Verify Installation

```bash
ffmpeg -version
# Should output version info
```

---

## Step 5 — Download Mini-Omni2 Model Checkpoints

Mini-Omni2 is the 541M-parameter multimodal AI model that confirms critical alerts. You need to download 3 checkpoint files (~3.5 GB total).

### Create the Checkpoint Directory

```bash
mkdir -p mini-omni2/checkpoint
```

### Download the Model Files

Download these 3 files into `mini-omni2/checkpoint/`:

| File | Size | Purpose |
|---|---|---|
| `lit_model.pth` | 2.7 GB | Main GPT transformer weights |
| `small.pt` | 461 MB | Whisper audio encoder |
| `ViT-B-32.pt` | 338 MB | CLIP vision encoder |

> **Download source:** These are available from the Mini-Omni2 model repository. See `mini-omni2/README.md` for download links.

### Verify Checkpoints

```bash
ls mini-omni2/checkpoint/
# Expected: lit_model.pth  small.pt  ViT-B-32.pt
```

> **Note:** The system works without Mini-Omni2 checkpoints — it will skip multimodal confirmation but all other pipelines (vision, audio, voice, decision engine) will function normally.

---

## Step 6 — Configure Environment Variables

### Copy the Example File

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

### Edit Configuration (Optional)

Open `.env` and customize as needed:

```env
# Server
ECHOGUARD_HOST=127.0.0.1
ECHOGUARD_PORT=8000
ECHOGUARD_BED_ID=203

# AI Pipelines
ECHOGUARD_OMNI_DEVICE=cpu
ECHOGUARD_VISION_FPS=2
ECHOGUARD_AUDIO_SAMPLE_RATE=16000

# Debug
ECHOGUARD_DEBUG=true
ECHOGUARD_LOG_LEVEL=INFO
```

> **Note:** The `.env` file is entirely optional. EchoGuard runs with sensible defaults defined in `utils/config.py`. Only create `.env` if you need to override settings.

---

## Step 7 — Verify Hardware

### Check Webcam

```bash
python -c "import cv2; cap = cv2.VideoCapture(0); print('Webcam OK' if cap.isOpened() else 'Webcam NOT found'); cap.release()"
```

### Check Microphone

```bash
python -c "import sounddevice as sd; print(sd.query_devices()); print('Mic OK')"
```

### Check GPU (Optional)

```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'CPU mode')"
```

> **No webcam or microphone?** No problem — use Demo Mode (Step 10) to simulate all events.

---

## Step 8 — Run the System

### Single Command Launch

```bash
python main.py
```

This **one command** starts everything:

| Order | Component | What It Does |
|---|---|---|
| 1 | FastAPI Backend | REST API + WebSocket on `localhost:8000` |
| 2 | Vision Pipeline | OpenCV webcam analysis at 2 FPS |
| 3 | Audio Pipeline | YAMNet microphone analysis (521 classes) |
| 4 | Voice Assistant | "AI Nurse" wake-word listener |
| 5 | Decision Engine | Multi-signal fusion (18 rules) |
| 6 | Reasoning Engine | Event correlation + evidence builder |
| 7 | Pipeline Supervisor | Auto-restart on crash (5 retries) |
| 8 | Mini-Omni2 Server | Multimodal AI on `localhost:60808` |

### Expected Console Output

```
╔══════════════════════════════════════════════╗
║                                              ║
║   🛡️  E C H O G U A R D                     ║
║   AI Patient Monitoring System               ║
║                                              ║
║   Dashboard:  http://localhost:8000           ║
║   API Docs:   http://localhost:8000/docs      ║
║                                              ║
╚══════════════════════════════════════════════╝

[SERVER]   ✅ FastAPI server ready on http://0.0.0.0:8000
[CAMERA]   ✅ Vision pipeline started — webcam @ 2 FPS
[AUDIO]    ✅ Audio pipeline started — YAMNet loaded (521 classes)
[VOICE]    ✅ Voice assistant listening for "AI Nurse"
[OMNI]     ✅ Mini-Omni2 server ready on port 60808 (CPU mode)
[SYSTEM]   ✅ All systems operational
```

---

## Step 9 — Open the Dashboard

Open your web browser and navigate to:

```
http://localhost:8000
```

You should see:
- **6 Status Cards** — System, Audio AI, Vision AI, Voice AI, Mini-Omni2, Alert Count
- **Patient Status** — Current state (Idle, Movement, Fall, Emergency)
- **Active Alerts** — Severity-colored alert cards
- **Live Event Feed** — Scrolling table of audio/vision events
- **Connection Status** — Green dot = connected

### Verify System Health

```bash
curl http://localhost:8000/status
curl http://localhost:8000/health
```

---

## Step 10 — Test with Demo Mode

If you don't have a webcam/microphone, or want to see the system in action quickly:

### Start Demo Mode

Click **"🎬 Start Demo"** on the dashboard topbar, or:

```bash
curl -X POST http://localhost:8000/demo/start
```

### What Gets Simulated

- **Audio events**: cough, crying, screaming, glass breaking, impact sounds
- **Vision events**: patient motion, falls, floor detection, bed exits
- **Alerts**: patient fall (CRITICAL), distress (HIGH), bed exit (HIGH)
- Events appear on the dashboard identically to real detections

### Stop Demo Mode

Click **"■ Stop Demo"** on the dashboard, or:

```bash
curl -X POST http://localhost:8000/demo/stop
```

---

## Project Structure Overview

```
genztech/
├── main.py                  # 🚀 System entry point — starts everything
├── requirements.txt         # 📋 Python dependencies
├── .env.example             # 🔧 Environment variable template
│
├── ai_engine/               # 🧠 AI Pipeline Modules
│   ├── ai_controller.py     #    Orchestrator — starts/stops all pipelines
│   ├── camera_pipeline.py   #    OpenCV vision — fall, motion, zone detection
│   ├── audio_pipeline.py    #    YAMNet 521-class audio classification
│   ├── voice_assistant.py   #    Wake-word "AI Nurse" + distress detection
│   ├── decision_engine.py   #    Multi-signal fusion (18 rules)
│   ├── reasoning_engine.py  #    Event correlation + Mini-Omni2 confirmation
│   ├── omni_client.py       #    Mini-Omni2 lifecycle management
│   ├── cough_trainer.py     #    Personalized cough model training
│   ├── bedside_monitor.py   #    OpenCV overlay display
│   └── demo_mode.py         #    Event simulator for demos
│
├── backend/                 # 🌐 FastAPI Backend
│   ├── server.py            #    REST API + WebSocket + static files
│   ├── alerts.py            #    Pydantic data models + AlertStore
│   ├── event_queue.py       #    Async event processing queue
│   ├── websocket_manager.py #    WebSocket broadcast manager
│   └── system_health.py     #    Health report builder
│
├── webapp/                  # 📊 Dashboard Frontend
│   ├── index.html           #    Dashboard HTML
│   ├── dashboard.js         #    WebSocket client + rendering
│   └── styles.css           #    Dark-theme styling
│
├── utils/                   # 🔧 Shared Utilities
│   ├── config.py            #    All system constants and thresholds
│   ├── logger.py            #    Color-coded console logger
│   └── event_sender.py      #    HTTP sender with retry logic
│
├── mini-omni2/              # 🤖 Mini-Omni2 AI Model
│   ├── server.py            #    Flask inference server (port 60808)
│   ├── checkpoint/          #    Model weights (~3.5 GB)
│   └── ...                  #    Model architecture + utilities
│
├── docs/                    # 📖 Documentation
│   ├── local-setup.md       #    This file
│   ├── frontend-setup.md    #    Frontend setup guide
│   ├── backend-setup.md     #    Backend setup guide
│   └── ...                  #    Additional docs
│
├── tests/                   # 🧪 Test Suites
├── data/snapshots/          # 📸 Evidence camera snapshots
├── cough_data/              # 🫁 Cough training samples
└── models/                  # 📦 Custom model weights
```

---

## Common Issues & Fixes

### Installation Issues

| Issue | Cause | Fix |
|---|---|---|
| `pip install` fails with build errors | Missing C compiler or system libs | Install Visual Studio Build Tools (Windows) or `build-essential` (Linux) |
| `setuptools` error on Python 3.13 | Deprecated `pkg_resources` | `pip install setuptools --upgrade` |
| `sounddevice` import error | PortAudio not installed | Windows: auto-included; macOS: `brew install portaudio`; Linux: `sudo apt install portaudio19-dev` |
| TensorFlow install fails | Python version incompatible | Use Python 3.10–3.12 for best TensorFlow compatibility |

### Runtime Issues

| Issue | Cause | Fix |
|---|---|---|
| `Address already in use` (port 8000) | Previous instance still running | Kill process: `Get-Process python \| Stop-Process -Force` (Windows) or `pkill -f python` (Linux/macOS) |
| `No webcam found` | Camera not connected or in use | Connect webcam or use Demo Mode |
| `No microphone found` | Mic not connected or permissions | Check OS audio settings; allow microphone access |
| Mini-Omni2 fails to load | Checkpoint files missing | Download all 3 files to `mini-omni2/checkpoint/` |
| Mini-Omni2 out of memory | Not enough RAM for 3.5 GB model | Close other applications; need 8 GB+ RAM |
| Dashboard shows "Disconnected" | Backend not running | Start with `python main.py` first |
| No events on dashboard | Pipelines not detecting anything | Use Demo Mode for testing; ensure webcam/mic are working |

### Windows-Specific

| Issue | Cause | Fix |
|---|---|---|
| PowerShell script execution blocked | Script execution policy | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| FFmpeg not found after install | PATH not refreshed | Restart PowerShell or run: `$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")` |
| PortAudio crash/segfault | sounddevice `InputStream` lifecycle | Already fixed in current codebase (persistent InputStream) |

### macOS-Specific

| Issue | Cause | Fix |
|---|---|---|
| Camera permission denied | macOS privacy settings | System Preferences → Privacy & Security → Camera → Allow Terminal/Python |
| Microphone permission denied | macOS privacy settings | System Preferences → Privacy & Security → Microphone → Allow Terminal/Python |

---

## Next Steps

Once the system is running:

1. **Explore the Dashboard** — Monitor real-time events, alerts, and patient status
2. **Test Demo Mode** — Click "Start Demo" to see simulated events
3. **Try Voice Commands** — Say "AI Nurse" to activate the voice assistant
4. **Train Cough Detection** — Use the Cough Training panel on the dashboard to record patient-specific cough samples
5. **Check API Docs** — Visit `http://localhost:8000/docs` for interactive API documentation
6. **Read the README** — See `README.md` for full feature documentation and architecture details

### Related Documentation

- [Frontend Setup Guide](frontend-setup.md) — Dashboard customization and testing
- [Backend Setup Guide](backend-setup.md) — API endpoints, data models, and configuration
- [EchoGuard Complete Analysis](EchoGuard_Complete_Analysis.md) — Full system analysis report
