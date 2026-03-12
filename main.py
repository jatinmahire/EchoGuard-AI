"""
EchoGuard -- Main System Launcher
Starts the entire monitoring system from a single command:

    python main.py

This script:
    1. Starts the FastAPI backend server (with dashboard)
    2. Starts the AIController (camera + audio + reasoning + voice)
    3. Supervises all pipelines -- auto-restarts on crash
    4. Prints system status to console
"""

import sys
import os
import time
import signal
import threading
import traceback
import faulthandler

# Enable faulthandler to print tracebacks on segfaults/crashes
faulthandler.enable()

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.config import Config
from utils.logger import get_logger
from utils.event_sender import wait_for_server
from ai_engine.ai_controller import AIController

log = get_logger("SYSTEM")


def _unhandled_exception(exc_type, exc_value, exc_tb):
    """Log unhandled exceptions instead of silently dying."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    log.error(f"UNHANDLED EXCEPTION: {exc_type.__name__}: {exc_value}")
    traceback.print_exception(exc_type, exc_value, exc_tb)


def _thread_exception(args):
    """Log unhandled exceptions from threads."""
    log.error(f"THREAD CRASH [{args.thread.name}]: {args.exc_type.__name__}: {args.exc_value}")
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback)


sys.excepthook = _unhandled_exception
threading.excepthook = _thread_exception

# Module-level controller reference so server.py can access stats
_controller: AIController | None = None
_shutdown_event = threading.Event()


def get_controller() -> AIController | None:
    """Access the AI controller from other modules (e.g., server.py)."""
    return _controller


def _handle_shutdown(signum, frame):
    """Handle SIGINT/SIGTERM for clean shutdown."""
    sig_name = signal.Signals(signum).name
    log.info(f"Received {sig_name} -- initiating shutdown")
    _shutdown_event.set()


# ══════════════════════════════════════════════════════════════════
#  BACKEND SERVER (runs in a thread)
# ══════════════════════════════════════════════════════════════════

def start_backend_server():
    """Start the FastAPI backend server in a background thread."""
    import uvicorn
    log.info(f"Starting backend server on {Config.SERVER_HOST}:{Config.SERVER_PORT}")
    uvicorn.run(
        "backend.server:app",
        host=Config.SERVER_HOST,
        port=Config.SERVER_PORT,
        log_level="warning",
        access_log=False,
    )


# ══════════════════════════════════════════════════════════════════
#  STARTUP BANNER
# ══════════════════════════════════════════════════════════════════

def print_banner():
    banner = """
    ╔══════════════════════════════════════════════╗
    ║                                              ║
    ║   🛡️  E C H O G U A R D                     ║
    ║   AI Patient Monitoring System               ║
    ║                                              ║
    ║   Dashboard:  http://localhost:8000           ║
    ║   API Docs:   http://localhost:8000/docs      ║
    ║   Health:     http://localhost:8000/health     ║
    ║   WebSocket:  ws://localhost:8000/ws           ║
    ║                                              ║
    ╚══════════════════════════════════════════════╝
    """
    print(banner)


# ══════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print_banner()
    log.info("EchoGuard system starting...")

    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)
    # Windows uses SIGBREAK for Ctrl+Break
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _handle_shutdown)

    # ── 1. Start backend server in background thread ─────────────
    server_thread = threading.Thread(target=start_backend_server, daemon=True)
    server_thread.start()
    log.info("Backend server thread started")

    # ── 2. Wait for server readiness ─────────────────────────────
    wait_for_server(timeout=15)

    # ── 3. Create and start the AI controller ────────────────────
    try:
        _controller = AIController()
        _controller.start()
        log.info("EchoGuard system fully operational")
    except Exception as e:
        log.error(f"AI controller failed to start: {e}")
        log.warning("Server is running but AI modules are down. Dashboard still accessible.")

    log.info("Press Ctrl+C to stop")

    # ── 4. Robust keepalive loop — stays running until user stops ─
    try:
        while not _shutdown_event.is_set():
            try:
                # Keep the main thread alive — poll every 2 seconds
                _shutdown_event.wait(timeout=2.0)
            except Exception:
                # Catch any unexpected error and keep running
                time.sleep(2.0)

    except KeyboardInterrupt:
        log.info("Interrupted by user (Ctrl+C)")
    except Exception as e:
        log.error(f"Unexpected error in main loop: {e}")

    # ── 5. Graceful shutdown ─────────────────────────────────────
    log.info("EchoGuard system shutting down...")
    try:
        if _controller:
            _controller.stop()
    except Exception as e:
        log.warning(f"Error during shutdown: {e}")
    log.info("EchoGuard system terminated cleanly")
    sys.exit(0)
