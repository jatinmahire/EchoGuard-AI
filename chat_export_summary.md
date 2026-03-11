# EchoGuard — Chat & Project Progress Export

This is a comprehensive summary of the tasks, conversations, and fixes we completed during our session to upgrade and stabilize the **EchoGuard** AI Patient Monitoring System.

## 1. Dashboard Status Inversion & Connection Fixes
* **Issue**: The dashboard was showing "Standby" when the system was running and "Online" when it was offline. Connections were misaligned.
* **Fixes**:
  * Corrected the WebSocket broadcast mismatch in `backend/server.py`.
  * Updated field names in `webapp/dashboard.js` (`pollHealth` function) to correctly read the system states.
  * Ensured `event_sender.py` and `ai_controller.py` broadcast the accurate status of the Voice AI and Mini-Omni2 modules.

## 2. Bed Fall Detection Implementation
* **Issue**: The system needed to specifically detect when a patient falls from a *bed* to the floor, not just general falls.
* **Fixes**:
  * Upgraded `camera_pipeline.py` with multi-frame centroid history tracking (5 frames).
  * Added logic to detect downward trajectories and patient pose analysis (width > height) specifically passing through the configured bed zones.
  * Added `bed_fall` as a new `CRITICAL` event in `config.py`.
  * Updated `decision_engine.py` with new correlation rules (e.g., `bed_fall` + `impact_sound` = CRITICAL alert).
  * Updated the dashboard (`dashboard.js`) to trigger emergency UI states when a `bed_fall` vision event is received.

## 3. Bedside AI Monitor
* **Issue**: The user needed a live monitor view (for the bedside) showing real-time AI states, detection bounding boxes, bed zones, and audio dB levels.
* **Fixes**:
  * Created `bedside_monitor.py` which uses OpenCV (`cv2`) to draw the webcam feed.
  * Added overlay tracking for bed zones, floor zones, and bounding boxes.
  * Added a dynamic **Audio dB level bar** to the right side of the monitor, including color-coding and cough detection indicators.
  * **Crash Fix**: Wrapped the `cv2.waitKey()` and window close events in safe exception handlers so closing the bedside monitor window naturally does *not* crash the entire `main.py` application.

## 4. Audio Pipeline & TensorFlow Hardware Fixes
* **Issue**: The audio pipeline was stuck in `DEGRADED_NO_MODEL` state, the microphone wasn't picking up, and YAMNet wasn't loading.
* **Fixes**:
  * Diagnosed that `tensorflow` and `tensorflow_hub` were missing from the Python environment.
  * Installed `tensorflow==2.21.0`. 
  * Downgraded `setuptools<81` to restore the deprecated `pkg_resources` module required by TensorFlow Hub on Python 3.13.
  * Verified `sounddevice` was properly picking up the hardware microphone. The audio pipeline successfully started suppressing duplicate speech events, confirming audio is being captured and classified.

## 5. Main Application Stability (Keepalive Loop)
* **Issue**: `main.py` was shutting down automatically after a few minutes with exit code 1.
* **Fixes**:
  * Replaced `_shutdown_event.wait()` with a robust keepalive polling loop (`while not _shutdown_event.is_set():`).
  * Added a global exception handler around the AI controller initialization so that if one module fails, the backend Server thread remains alive and the dashboard remains accessible.
  * Handled Windows `SIGBREAK` cleanly alongside `SIGINT`/`SIGTERM`.

## 6. Cough Training Module
* **Issue**: The user requested a way to train the AI to recognize specific cough frequencies at different decibels and alert accordingly.
* **Fixes**:
  * Verified the existence of `ai_engine/cough_trainer.py` which extracts 30 audio features (MFCC, spectral centroid, zero-crossing, dB levels).
  * Verified the backend endpoints (`/cough/record`, `/cough/train`, `/cough/status`).
  * Verified the UI panel in `webapp/index.html` and its event listeners in `webapp/dashboard.js` are correctly wired. 

## Next Steps / Instructions for Use
1. **To start the system**: Run `python main.py` in your terminal.
2. **Dashboard**: Open `http://localhost:8000`. You will see the Cough Training panel at the bottom left.
3. **Training the Cough Model**:
   * Click **"🫁 Record Cough"** and cough into your microphone for 3 seconds. Repeat this 10+ times.
   * Click **"🔇 Record Background"** and stay quiet for 3 seconds. Repeat this 10+ times.
   * Click **"🧠 Train Model"** — the system will train a Random Forest classifier and display its accuracy.
   * Your coughs will now be auto-detected in real-time alongside standard audio events.

*(Export Generated on 2026-03-12)*
