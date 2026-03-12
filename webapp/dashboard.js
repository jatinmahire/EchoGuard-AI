/**
 * EchoGuard — Real-Time Dashboard (Phase 3.2)
 * Connects to ws://localhost:8000/ws for live updates.
 *
 * Panels:
 *   1. Live Event Feed   — audio/vision events in table
 *   2. Active Alerts     — severity-colored alert cards
 *   3. System Health     — queue, events, uptime
 *   4. Patient Status    — idle / movement / voice / fall / emergency
 *   5. Connection Status — green/red dot
 *   + Evidence modal     — snapshot + details on alert click
 *   + Alert sound        — plays on CRITICAL
 */

"use strict";

// ── State ───────────────────────────────────────────────────────
let ws = null;
let wsReconnectTimer = null;
let eventCount = 0;
let alertCount = 0;
const MAX_EVENTS = 100;
const MAX_ALERTS = 50;
const MAX_ALERT_IDS = 200;
const startTime = Date.now();
let healthPollTimer = null;

// ── Duplicate Alert Prevention ──────────────────────────────────
const processedAlertIds = [];
const processedAlertSet = new Set();

// ── Snapshot Preload Cache ──────────────────────────────────────
const SNAPSHOT_CACHE_MAX = 10;
const snapshotCache = new Map();  // snapshotUrl -> Image
const snapshotCacheKeys = [];     // FIFO order

function preloadSnapshot(snapshotPath) {
    if (!snapshotPath) return;
    const url = `/snapshots/${snapshotPath.split('/').pop()}`;
    if (snapshotCache.has(url)) return;

    const img = new Image();
    img._loaded = false;
    img.onload = () => { img._loaded = true; };
    img.onerror = () => { img._failed = true; };
    img.src = url;

    snapshotCache.set(url, img);
    snapshotCacheKeys.push(url);

    // FIFO eviction
    while (snapshotCacheKeys.length > SNAPSHOT_CACHE_MAX) {
        snapshotCache.delete(snapshotCacheKeys.shift());
    }
}

// ── DOM Elements ────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);

const els = {
    connectionStatus: $("connectionStatus"),
    clock: $("clock"),
    systemStatus: $("systemStatus"),
    audioStatus: $("audioStatus"),
    visionStatus: $("visionStatus"),
    voiceStatus: $("voiceStatus"),
    omniStatus: $("omniStatus"),
    alertCount: $("alertCount"),
    alertList: $("alertList"),
    eventTableBody: $("eventTableBody"),
    eventCount: $("eventCount"),
    clearAlerts: $("clearAlerts"),
    patientStateIcon: $("patientStateIcon"),
    patientStateText: $("patientStateText"),
    patientStateSub: $("patientStateSub"),
    patientState: $("patientState"),
    healthQueue: $("healthQueue"),
    healthEvents: $("healthEvents"),
    healthAlerts: $("healthAlerts"),
    healthUptime: $("healthUptime"),
    evidenceModal: $("evidenceModal"),
    modalClose: $("modalClose"),
    modalBody: $("modalBody"),
    evidenceImage: $("evidenceImage"),
    noSnapshot: $("noSnapshot"),
    evidenceDetails: $("evidenceDetails"),
    alertSound: $("alertSound"),
};

// ── Patient States ──────────────────────────────────────────────
const PATIENT_STATES = {
    idle:        { icon: "😴", text: "Idle",               sub: "No activity detected",    cls: "state-idle" },
    movement:    { icon: "🚶", text: "Movement Detected",  sub: "Patient is moving",       cls: "state-movement" },
    voice:       { icon: "🗣️", text: "Voice Interaction",  sub: "AI Nurse conversation",   cls: "state-voice" },
    fall:        { icon: "⚠️", text: "Possible Fall",       sub: "Fall detected — verifying", cls: "state-fall" },
    emergency:   { icon: "🆘", text: "Emergency Confirmed", sub: "Alert sent to staff",     cls: "state-emergency" },
};

let currentPatientState = "idle";
let patientStateTimer = null;

// ══════════════════════════════════════════════════════════════════
//  WEBSOCKET CONNECTION
// ══════════════════════════════════════════════════════════════════

function connectWebSocket() {
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${location.host}/ws`;

    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        setConnectionStatus(true);
        console.log("[WS] Connected to", wsUrl);
    };

    ws.onclose = () => {
        setConnectionStatus(false);
        console.warn("[WS] Disconnected — reconnecting in 3s");
        wsReconnectTimer = setTimeout(connectWebSocket, 3000);
    };

    ws.onerror = (e) => {
        console.error("[WS] Error:", e);
    };

    ws.onmessage = (e) => {
        try {
            const msg = JSON.parse(e.data);
            handleWSMessage(msg);
        } catch (err) {
            console.error("[WS] Parse error:", err);
        }
    };
}

function setConnectionStatus(connected) {
    const dot = els.connectionStatus.querySelector(".status-dot");
    const text = els.connectionStatus.querySelector(".status-text");
    if (connected) {
        dot.className = "status-dot connected";
        text.textContent = "Connected";
        els.systemStatus.textContent = "Online";
        els.systemStatus.className = "stat-value status-running";
    } else {
        dot.className = "status-dot disconnected";
        text.textContent = "Disconnected";
        els.systemStatus.textContent = "Offline";
        els.systemStatus.className = "stat-value status-error";
    }
}

// ══════════════════════════════════════════════════════════════════
//  MESSAGE HANDLERS
// ══════════════════════════════════════════════════════════════════

function handleWSMessage(msg) {
    switch (msg.type) {
        case "audio_event":
            addEventRow("audio", msg.data);
            updatePatientState("movement");
            break;
        case "vision_event":
            addEventRow("vision", msg.data);
            handleVisionEvent(msg.data);
            break;
        case "alert":
            addAlert(msg.data);
            break;
        case "pipeline_status":
            updatePipelineStatus(msg.data);
            break;
        case "health":
            updateHealthPanel(msg.data);
            break;
        default:
            console.log("[WS] Unknown message type:", msg.type);
    }
}

function handleVisionEvent(data) {
    const ev = data.event || "";
    if (ev.includes("bed_fall")) {
        updatePatientState("emergency");
    } else if (ev.includes("fall") || ev.includes("floor")) {
        updatePatientState("fall");
    } else if (ev.includes("standing") || ev.includes("movement") || ev.includes("motion")) {
        updatePatientState("movement");
    } else {
        updatePatientState("movement");
    }
}

// ══════════════════════════════════════════════════════════════════
//  LIVE EVENT FEED
// ══════════════════════════════════════════════════════════════════

function addEventRow(source, data) {
    eventCount++;
    els.eventCount.textContent = `${eventCount} events`;

    // Remove empty-row placeholder
    const emptyRow = els.eventTableBody.querySelector(".empty-row");
    if (emptyRow) emptyRow.remove();

    const row = document.createElement("tr");
    row.className = `event-row severity-${(data.severity || "low").toLowerCase()}`;

    const time = data.timestamp
        ? new Date(data.timestamp).toLocaleTimeString()
        : new Date().toLocaleTimeString();

    const severity = data.severity || "info";
    const confidence = data.confidence != null
        ? `${Math.round(data.confidence * 100)}%`
        : "--";

    row.innerHTML = `
        <td class="event-time">${time}</td>
        <td><span class="source-badge source-${source}">${source}</span></td>
        <td><span class="severity-badge sev-${severity.toLowerCase()}">${severity}</span></td>
        <td class="event-name">${data.event || data.alert_type || "unknown"}</td>
        <td class="event-conf">${confidence}</td>
    `;

    // Prepend (newest first)
    els.eventTableBody.prepend(row);

    // Limit rows
    while (els.eventTableBody.children.length > MAX_EVENTS) {
        els.eventTableBody.lastChild.remove();
    }

    // Flash animation
    row.classList.add("flash-new");
    setTimeout(() => row.classList.remove("flash-new"), 1500);
}

// ══════════════════════════════════════════════════════════════════
//  ACTIVE ALERTS PANEL
// ══════════════════════════════════════════════════════════════════

function addAlert(data) {
    // ── Duplicate check ─────────────────────────────────────
    const alertId = data.alert_id || data.timestamp || `${data.alert_type}_${Date.now()}`;
    if (processedAlertSet.has(alertId)) {
        console.log("[DASHBOARD] Duplicate alert ignored.");
        return;
    }
    processedAlertSet.add(alertId);
    processedAlertIds.push(alertId);
    // Trim to MAX_ALERT_IDS to prevent memory growth
    while (processedAlertIds.length > MAX_ALERT_IDS) {
        processedAlertSet.delete(processedAlertIds.shift());
    }

    // Preload snapshot image if available
    const evidence = data.evidence || {};
    if (evidence.snapshot_path) {
        preloadSnapshot(evidence.snapshot_path);
    }

    alertCount++;
    els.alertCount.textContent = alertCount;

    // Remove empty state
    const emptyState = els.alertList.querySelector(".empty-state");
    if (emptyState) emptyState.remove();

    const severity = (data.severity || "medium").toLowerCase();
    const confidence = data.confidence != null
        ? `${Math.round(data.confidence * 100)}%`
        : "--";
    const time = data.timestamp
        ? new Date(data.timestamp).toLocaleTimeString()
        : new Date().toLocaleTimeString();

    const alertCard = document.createElement("div");
    alertCard.className = `alert-card alert-${severity}`;
    const bedLabel = data.bed_id ? `Bed ${data.bed_id}` : "";
    alertCard.innerHTML = `
        <div class="alert-card-header">
            <span class="alert-severity sev-${severity}">${severity.toUpperCase()}</span>
            <span class="alert-time">${time}</span>
        </div>
        <div class="alert-card-body">
            <div class="alert-type">${data.alert_type || "Unknown Alert"}</div>
            ${bedLabel ? `<div class="alert-bed" style="font-weight:700;color:#0ea5e9;margin:2px 0">${bedLabel}</div>` : ""}
            <div class="alert-confidence">Confidence: ${confidence}</div>
        </div>
        <div class="alert-card-footer">
            <button class="btn-evidence" data-alert='${JSON.stringify(data).replace(/'/g, "&apos;")}'>
                📸 Evidence
            </button>
        </div>
    `;

    // Attach evidence click handler
    alertCard.querySelector(".btn-evidence").addEventListener("click", (e) => {
        const alertData = JSON.parse(e.target.dataset.alert);
        showEvidenceModal(alertData);
    });

    // Prepend (newest first)
    els.alertList.prepend(alertCard);

    // Limit alerts
    while (els.alertList.children.length > MAX_ALERTS) {
        els.alertList.lastChild.remove();
    }

    // Update patient state for severe alerts
    if (severity === "critical") {
        updatePatientState("emergency");
        playAlertSound();
    } else if (severity === "high") {
        updatePatientState("fall");
    }

    // Also add to event feed
    addEventRow("alert", data);

    // Flash the alert card
    alertCard.classList.add("flash-alert");
    setTimeout(() => alertCard.classList.remove("flash-alert"), 2000);
}

function playAlertSound() {
    try {
        // Generate a beep using Web Audio API
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.frequency.value = 880;
        osc.type = "square";
        gain.gain.value = 0.3;
        osc.start();
        setTimeout(() => { osc.stop(); ctx.close(); }, 400);
    } catch (e) {
        console.warn("Alert sound failed:", e);
    }
}

// ══════════════════════════════════════════════════════════════════
//  PATIENT STATUS PANEL
// ══════════════════════════════════════════════════════════════════

function updatePatientState(state) {
    if (!PATIENT_STATES[state]) return;

    // Don't downgrade from emergency unless it's been a while
    if (currentPatientState === "emergency" && state !== "idle") return;

    currentPatientState = state;
    const s = PATIENT_STATES[state];

    els.patientStateIcon.textContent = s.icon;
    els.patientStateText.textContent = s.text;
    els.patientStateSub.textContent = s.sub;

    // Remove old state classes, add new
    els.patientState.className = "patient-state " + s.cls;

    // Auto-revert to idle after some time (unless emergency)
    clearTimeout(patientStateTimer);
    if (state !== "emergency" && state !== "idle") {
        patientStateTimer = setTimeout(() => updatePatientState("idle"), 15000);
    }
    if (state === "emergency") {
        patientStateTimer = setTimeout(() => updatePatientState("idle"), 60000);
    }
}

// ══════════════════════════════════════════════════════════════════
//  PIPELINE STATUS
// ══════════════════════════════════════════════════════════════════

function updatePipelineStatus(data) {
    if (data.audio) {
        els.audioStatus.textContent = capitalize(data.audio);
        els.audioStatus.className = "stat-value status-" + statusClass(data.audio);
    }
    if (data.vision) {
        els.visionStatus.textContent = capitalize(data.vision);
        els.visionStatus.className = "stat-value status-" + statusClass(data.vision);
    }
    if (data.voice_assistant) {
        els.voiceStatus.textContent = capitalize(data.voice_assistant);
        els.voiceStatus.className = "stat-value status-" + statusClass(data.voice_assistant);
    }
    if (data.omni) {
        els.omniStatus.textContent = capitalize(data.omni);
        els.omniStatus.className = "stat-value status-" + statusClass(data.omni);
    }
}

function statusClass(status) {
    if (!status) return "standby";
    const s = status.toLowerCase();
    if (s === "running" || s === "listening" || s === "conversation" || s === "ready") return "running";
    if (s === "error" || s === "crashed") return "error";
    if (s === "loading" || s === "recovering") return "degraded";
    if (s.includes("degraded")) return "degraded";
    return "standby";
}

function capitalize(str) {
    return str.charAt(0).toUpperCase() + str.slice(1);
}

// ══════════════════════════════════════════════════════════════════
//  SYSTEM HEALTH
// ══════════════════════════════════════════════════════════════════

function updateHealthPanel(data) {
    if (data.queue_size != null) els.healthQueue.textContent = data.queue_size;
    if (data.events_processed != null) els.healthEvents.textContent = data.events_processed;
    if (data.alerts_total != null) els.healthAlerts.textContent = data.alerts_total;
    if (data.uptime_seconds != null) {
        els.healthUptime.textContent = formatUptime(data.uptime_seconds);
    }
}

function pollHealth() {
    fetch("/health")
        .then(r => r.json())
        .then(data => {
            if (data.queue_size != null) els.healthQueue.textContent = data.queue_size;
            if (data.alerts_total != null) els.healthAlerts.textContent = data.alerts_total;
            if (data.events_total != null) els.healthEvents.textContent = data.events_total;
            if (data.uptime_seconds != null) {
                els.healthUptime.textContent = formatUptime(data.uptime_seconds);
            }
            // Update pipeline statuses from health — use correct field names
            const pipelineData = {};
            if (data.audio_pipeline_status) pipelineData.audio = data.audio_pipeline_status;
            if (data.vision_pipeline_status) pipelineData.vision = data.vision_pipeline_status;
            if (data.voice_assistant_status) pipelineData.voice_assistant = data.voice_assistant_status;
            if (data.omni_server_status) pipelineData.omni = data.omni_server_status;
            if (Object.keys(pipelineData).length > 0) {
                updatePipelineStatus(pipelineData);
            }
        })
        .catch(() => {});

    // Also poll /status for voice/omni statuses
    fetch("/status")
        .then(r => r.json())
        .then(data => {
            const statusData = {};
            if (data.audio_pipeline) statusData.audio = data.audio_pipeline;
            if (data.vision_pipeline) statusData.vision = data.vision_pipeline;
            if (data.voice_assistant) statusData.voice_assistant = data.voice_assistant;
            if (data.omni) statusData.omni = data.omni;
            if (Object.keys(statusData).length > 0) {
                updatePipelineStatus(statusData);
            }
            // Update system status based on actual pipeline states
            const anyRunning = data.audio_pipeline === "running" ||
                               data.vision_pipeline === "running";
            if (anyRunning) {
                els.systemStatus.textContent = "Online";
                els.systemStatus.className = "stat-value status-running";
            }
        })
        .catch(() => {});
}

function formatUptime(seconds) {
    if (seconds < 60) return `${seconds}s`;
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${seconds % 60}s`;
    const h = Math.floor(seconds / 3600);
    const m = Math.floor((seconds % 3600) / 60);
    return `${h}h ${m}m`;
}

// ══════════════════════════════════════════════════════════════════
//  EVIDENCE MODAL
// ══════════════════════════════════════════════════════════════════

function showEvidenceModal(alertData) {
    const evidence = alertData.evidence || {};

    // ── Load snapshot image (use cache first) ───────────────
    const spinner = $("evidenceSpinner");
    els.evidenceImage.style.display = "none";
    els.noSnapshot.style.display = "none";
    els.noSnapshot.textContent = "No snapshot available";

    if (evidence.snapshot_path) {
        const url = `/snapshots/${evidence.snapshot_path.split('/').pop()}`;
        const cached = snapshotCache.get(url);

        if (cached && cached._loaded) {
            // Use preloaded image instantly
            els.evidenceImage.src = cached.src;
            els.evidenceImage.style.display = "block";
            if (spinner) spinner.style.display = "none";
        } else if (cached && cached._failed) {
            // Preload failed — show error
            if (spinner) spinner.style.display = "none";
            els.noSnapshot.textContent = "Evidence image unavailable";
            els.noSnapshot.style.display = "block";
        } else {
            // Fallback: lazy-load with spinner
            if (spinner) spinner.style.display = "flex";
            const img = els.evidenceImage;
            img.onload = () => {
                if (spinner) spinner.style.display = "none";
                img.style.display = "block";
                els.noSnapshot.style.display = "none";
            };
            img.onerror = () => {
                if (spinner) spinner.style.display = "none";
                img.style.display = "none";
                els.noSnapshot.textContent = "Evidence image unavailable";
                els.noSnapshot.style.display = "block";
            };
            img.src = url;
        }
    } else {
        if (spinner) spinner.style.display = "none";
        els.noSnapshot.style.display = "block";
    }

    // ── Details ─────────────────────────────────────────────
    const severity = (alertData.severity || "unknown").toUpperCase();
    const confidence = alertData.confidence != null
        ? `${Math.round(alertData.confidence * 100)}%`
        : "--";
    const audioEv = evidence.audio_event || alertData.audio_event || "None";
    const visionEv = evidence.vision_event || alertData.vision_event || "None";
    const explanation = alertData.explanation || "";
    const confScore = evidence.confidence_score != null
        ? `${Math.round(evidence.confidence_score * 100)}%`
        : confidence;

    els.evidenceDetails.innerHTML = `
        <div class="evidence-row">
            <span class="evidence-label">Alert Type</span>
            <span class="evidence-value">${alertData.alert_type || "Unknown"}</span>
        </div>
        <div class="evidence-row">
            <span class="evidence-label">Severity</span>
            <span class="evidence-value sev-${severity.toLowerCase()}">${severity}</span>
        </div>
        <div class="evidence-row">
            <span class="evidence-label">Confidence</span>
            <span class="evidence-value">${confScore}</span>
        </div>
        <div class="evidence-row">
            <span class="evidence-label">Audio Event</span>
            <span class="evidence-value">${audioEv}</span>
        </div>
        <div class="evidence-row">
            <span class="evidence-label">Vision Event</span>
            <span class="evidence-value">${visionEv}</span>
        </div>
        ${evidence.snapshot_path ? `
        <div class="evidence-row">
            <span class="evidence-label">Snapshot</span>
            <span class="evidence-value">${evidence.snapshot_path}</span>
        </div>` : ""}
        ${explanation ? `
        <div class="evidence-row evidence-explanation">
            <span class="evidence-label">AI Explanation</span>
            <span class="evidence-value">${explanation}</span>
        </div>` : ""}
    `;

    els.evidenceModal.classList.add("active");
}

function hideEvidenceModal() {
    els.evidenceModal.classList.remove("active");
    // Clear image src to free memory
    els.evidenceImage.src = "";
    els.evidenceImage.onload = null;
    els.evidenceImage.onerror = null;
}

// ══════════════════════════════════════════════════════════════════
//  CLOCK
// ══════════════════════════════════════════════════════════════════

function updateClock() {
    els.clock.textContent = new Date().toLocaleTimeString();

    // Update uptime locally
    const uptimeSec = Math.floor((Date.now() - startTime) / 1000);
    els.healthUptime.textContent = formatUptime(uptimeSec);
}

// ══════════════════════════════════════════════════════════════════
//  DEMO MODE
// ══════════════════════════════════════════════════════════════════

let demoRunning = false;

async function toggleDemo() {
    const btn = $("demoToggle");
    const label = $("demoLabel");

    try {
        btn.disabled = true;
        const endpoint = demoRunning ? "/demo/stop" : "/demo/start";
        const resp = await fetch(endpoint, { method: "POST" });
        const result = await resp.json();

        if (result.status === "started" || result.status === "already_running") {
            demoRunning = true;
            btn.classList.add("demo-active");
            label.textContent = "Stop Demo";
        } else {
            demoRunning = false;
            btn.classList.remove("demo-active");
            label.textContent = "Start Demo";
        }

        console.log(`[DEMO] ${result.message}`);
    } catch (err) {
        console.error("[DEMO] Toggle failed:", err);
    } finally {
        btn.disabled = false;
    }
}

async function checkDemoStatus() {
    try {
        const resp = await fetch("/demo/status");
        const data = await resp.json();
        const btn = $("demoToggle");
        const label = $("demoLabel");
        if (data.demo_running) {
            demoRunning = true;
            btn.classList.add("demo-active");
            label.textContent = "Stop Demo";
        } else {
            demoRunning = false;
            btn.classList.remove("demo-active");
            label.textContent = "Start Demo";
        }
    } catch { /* server may not be ready */ }
}

// ══════════════════════════════════════════════════════════════════
//  INITIALIZATION
// ══════════════════════════════════════════════════════════════════

function init() {
    // Connect WebSocket
    connectWebSocket();

    // Start clock
    setInterval(updateClock, 1000);
    updateClock();

    // Poll health every 10s
    healthPollTimer = setInterval(pollHealth, 10000);
    pollHealth();

    // Clear alerts button
    els.clearAlerts.addEventListener("click", () => {
        els.alertList.innerHTML = `
            <div class="empty-state active-monitoring">
                <span class="pulse-dot"></span>
                <p>Monitoring — No alerts detected</p>
            </div>
        `;
        alertCount = 0;
        els.alertCount.textContent = "0";
        processedAlertIds.length = 0;
        processedAlertSet.clear();
        updatePatientState("idle");
    });

    // Modal close
    els.modalClose.addEventListener("click", hideEvidenceModal);
    els.evidenceModal.addEventListener("click", (e) => {
        if (e.target === els.evidenceModal) hideEvidenceModal();
    });

    // Demo toggle button
    $("demoToggle").addEventListener("click", toggleDemo);
    checkDemoStatus();

    // ── Cough Training ──────────────────────────────────────────
    initCoughTraining();

    console.log("[EchoGuard] Dashboard initialized");
}


// ══════════════════════════════════════════════════════════════════
//  COUGH TRAINING SYSTEM
// ══════════════════════════════════════════════════════════════════

function initCoughTraining() {
    const btnCough = $("btnRecordCough");
    const btnBg = $("btnRecordBg");
    const btnTrain = $("btnTrainModel");

    if (!btnCough || !btnBg || !btnTrain) return;

    btnCough.addEventListener("click", () => recordCoughSample("cough", btnCough));
    btnBg.addEventListener("click", () => recordCoughSample("not_cough", btnBg));
    btnTrain.addEventListener("click", trainCoughModel);

    // Poll status on load
    refreshCoughStatus();
}

async function recordCoughSample(label, btnElement) {
    const statusEl = $("coughStatusText");
    const originalText = btnElement.textContent;

    btnElement.disabled = true;
    btnElement.classList.add("recording");
    statusEl.textContent = label === "cough"
        ? "🔴 Recording cough... (3s)"
        : "🔴 Recording background... (3s)";

    try {
        const res = await fetch("/cough/record", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ label, duration: 3.0 }),
        });
        const data = await res.json();

        if (data.status === "saved") {
            statusEl.textContent = `✅ Saved ${label} sample (${data.db_level} dB)`;
        } else if (data.status === "error") {
            statusEl.textContent = `❌ ${data.message}`;
        } else {
            statusEl.textContent = `⚠️ ${data.error || "Recording failed"}`;
        }

        refreshCoughStatus();
    } catch (err) {
        statusEl.textContent = `❌ Error: ${err.message}`;
    } finally {
        btnElement.disabled = false;
        btnElement.classList.remove("recording");
        btnElement.textContent = originalText;
    }
}

async function trainCoughModel() {
    const btnTrain = $("btnTrainModel");
    const statusEl = $("coughStatusText");

    btnTrain.disabled = true;
    btnTrain.textContent = "🧠 Training...";
    statusEl.textContent = "Training model — please wait...";

    try {
        const res = await fetch("/cough/train", { method: "POST" });
        const data = await res.json();

        if (data.status === "trained") {
            statusEl.textContent = `✅ Model trained! Accuracy: ${(data.accuracy * 100).toFixed(1)}%`;
        } else if (data.status === "insufficient_data") {
            statusEl.textContent = `⚠️ ${data.message}`;
        } else if (data.status === "missing_class") {
            statusEl.textContent = `⚠️ ${data.message}`;
        } else {
            statusEl.textContent = `❌ Training failed`;
        }

        refreshCoughStatus();
    } catch (err) {
        statusEl.textContent = `❌ Error: ${err.message}`;
    } finally {
        btnTrain.disabled = false;
        btnTrain.textContent = "🧠 Train Model";
    }
}

async function refreshCoughStatus() {
    try {
        const res = await fetch("/cough/status");
        const data = await res.json();

        // Update sample counts
        const coughCount = $("coughSampleCount");
        const bgCount = $("bgSampleCount");
        if (coughCount) coughCount.textContent = data.samples?.cough ?? 0;
        if (bgCount) bgCount.textContent = data.samples?.not_cough ?? 0;

        // Update model badge
        const badge = $("coughModelBadge");
        if (badge) {
            if (data.is_trained) {
                badge.textContent = `Trained (${(data.accuracy * 100).toFixed(0)}%)`;
                badge.classList.add("trained");
            } else {
                badge.textContent = "Not Trained";
                badge.classList.remove("trained");
            }
        }
    } catch (err) {
        console.warn("[COUGH] Status fetch failed:", err);
    }
}


// Start when DOM is ready
document.addEventListener("DOMContentLoaded", init);

