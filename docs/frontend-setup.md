# 📊 EchoGuard — Frontend Setup Guide

This document covers setting up, running, and customizing the EchoGuard nursing dashboard — the browser-based real-time monitoring UI.

---

## Overview

The EchoGuard frontend is a **vanilla JavaScript + HTML5 + CSS3** single-page application (no build tools, no Node.js required). It is served as static files directly by the FastAPI backend.

| Component | File | Purpose |
|---|---|---|
| HTML | `webapp/index.html` | Dashboard layout — topbar, status cards, alerts, events, cough training |
| JavaScript | `webapp/dashboard.js` | WebSocket client, event rendering, patient state machine, evidence modal |
| CSS | `webapp/styles.css` | Dark-theme styling with severity colors, pulse animations, responsive grid |

---

## Prerequisites

| Requirement | Details |
|---|---|
| **Web Browser** | Chrome, Firefox, Edge, or Safari (modern, ES6-compatible) |
| **Backend Running** | FastAPI server must be active at `http://localhost:8000` |
| **No Build Tools** | No npm, webpack, or bundler required — pure vanilla JS |

---

## How It Works

The frontend is served by FastAPI as static files:

```
FastAPI (backend/server.py)
  └── StaticFiles mount: /static → webapp/
  └── Route GET / → serves webapp/index.html
```

When a user opens `http://localhost:8000`, FastAPI serves `index.html`, which loads `styles.css` and `dashboard.js` from the `/static/` path.

---

## Running the Frontend

### Step 1: Start the Backend

The frontend cannot run standalone — it requires the backend WebSocket server:

```bash
# From the project root
python main.py
```

### Step 2: Open the Dashboard

Open your browser and navigate to:

```
http://localhost:8000
```

That's it — the dashboard connects automatically via WebSocket.

---

## Frontend Architecture

### WebSocket Connection

The dashboard connects to `ws://localhost:8000/ws` for real-time updates:

```
Browser (dashboard.js)
  ├── WebSocket → ws://localhost:8000/ws
  │   ├── Receives: audio_event, vision_event, alert, pipeline_status
  │   └── Auto-reconnects on disconnect (3-second retry)
  │
  └── HTTP Polling → GET /health (every 5 seconds)
      └── Updates system health panel (queue stats, uptime)
```

### Key JavaScript Functions

| Function | Purpose |
|---|---|
| `connectWebSocket()` | Establishes WS connection with auto-reconnect |
| `addAlert(data)` | Renders severity-colored alert card with evidence button |
| `addEvent(data)` | Adds row to live event feed table |
| `updatePipelineStatus(data)` | Updates 6 status indicator cards (green/red dots) |
| `updatePatientState(state)` | Drives patient state machine (Idle → Emergency) |
| `showEvidence(snapshot)` | Opens modal with camera snapshot + alert details |
| `toggleDemo()` | Starts/stops demo simulation mode via API |
| `preloadSnapshot(path)` | Pre-caches evidence images for instant display |

### Patient State Machine

```
😴 Idle ──► 🚶 Movement ──► ⚠️ Possible Fall ──► 🆘 Emergency
  │                                                    │
  ◄────────────────── Auto-reset (30s) ───────────────┘
```

---

## Customization

### Changing the Server URL

If the backend runs on a different host/port, update the WebSocket URL in `webapp/dashboard.js`:

```javascript
// Default connection
const WS_URL = `ws://${window.location.host}/ws`;
```

Since it uses `window.location.host`, it automatically adapts if you access it from a different address.

### Changing the Theme

Edit `webapp/styles.css`. Key CSS variables and classes:

| Element | CSS Class | What to Change |
|---|---|---|
| Background | `body` | `background` property |
| Alert card colors | `.alert-critical`, `.alert-high`, `.alert-medium`, `.alert-low` | `border-left` color |
| Status dot pulse | `.status-dot.connected` | `animation` keyframes |
| Font | `body` | `font-family` (currently uses Inter from Google Fonts) |

### Adding Dashboard Panels

1. Add HTML markup in `webapp/index.html` inside `<main class="dashboard">`
2. Add rendering logic in `webapp/dashboard.js`
3. Style with `webapp/styles.css`

---

## Environment Configuration

The frontend has no separate environment variables. All configuration is inherited from the backend:

| Setting | Source | Default |
|---|---|---|
| Server Host | `utils/config.py` → `Config.SERVER_HOST` | `127.0.0.1` |
| Server Port | `utils/config.py` → `Config.SERVER_PORT` | `8000` |
| WebSocket Path | Hardcoded in `dashboard.js` | `/ws` |
| Health Poll Interval | Hardcoded in `dashboard.js` | `5000ms` |

To override backend settings, see the `.env.example` file in the project root.

---

## Testing the Frontend

### With Live AI Pipelines

```bash
python main.py
# Open http://localhost:8000
# The dashboard will show real audio/vision events from webcam + microphone
```

### With Demo Mode (No Hardware Required)

1. Start the backend: `python main.py`
2. Open `http://localhost:8000`
3. Click **"🎬 Start Demo"** in the top bar
4. The dashboard receives simulated events (falls, distress, coughs, etc.)

### Manual API Testing

```bash
# Send a test audio event
curl -X POST http://localhost:8000/event/audio \
  -H "Content-Type: application/json" \
  -d '{"event": "cough", "confidence": 0.85, "severity": "low"}'

# Send a test alert
curl -X POST http://localhost:8000/alert \
  -H "Content-Type: application/json" \
  -d '{"alert_type": "Fall Detected", "severity": "critical", "confidence": 0.92, "source": "multi_signal", "description": "Test alert"}'
```

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| Dashboard shows "Disconnected" | Backend not running | Start backend: `python main.py` |
| No events appearing | AI pipelines not started or no webcam/mic | Use Demo Mode to test without hardware |
| WebSocket keeps reconnecting | Backend crashed or port conflict | Check terminal for errors; ensure port 8000 is free |
| Styles not loading | Browser cache | Hard refresh: `Ctrl+Shift+R` |
| Evidence modal empty | Snapshot file not found | Ensure `data/snapshots/` directory exists |

---

## File Reference

```
webapp/
├── index.html       # Dashboard HTML (topbar, cards, alerts, events, cough training)
├── dashboard.js     # WebSocket client + event rendering + patient state machine
└── styles.css       # Dark-theme CSS with severity colors + animations
```
