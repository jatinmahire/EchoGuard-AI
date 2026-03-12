"""
EchoGuard — Custom Logger
Provides colored console output with module-specific prefixes.
"""

import logging
import sys
from datetime import datetime


# ── ANSI Color Codes ─────────────────────────────────────────────
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


# ── Prefix → Color Mapping ──────────────────────────────────────
PREFIX_COLORS = {
    "SYSTEM":     Colors.CYAN,
    "SERVER":     Colors.GREEN,
    "AI":         Colors.MAGENTA,
    "AUDIO":      Colors.BLUE,
    "VISION":     Colors.YELLOW,
    "ALERT":      Colors.RED,
    "ENGINE":     Colors.WHITE,
    "WS":         Colors.CYAN,
    "OMNI":       Colors.MAGENTA,
    "VOICE":      Colors.GREEN,
    "REASON":     Colors.WHITE,
    "SENDER":     Colors.GRAY,
    "SUPERVISOR": Colors.YELLOW,
    "BEDSIDE":    Colors.CYAN,
    "DEBUG":      Colors.CYAN,
}


def get_logger(module_name: str) -> logging.Logger:
    """
    Create a logger for the given module with colored console output.

    Usage:
        from utils.logger import get_logger
        log = get_logger("AUDIO")
        log.info("Microphone ready")
    """
    logger = logging.getLogger(f"echoguard.{module_name}")

    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        logger.propagate = False  # Prevent duplicate output from root logger

        # Console handler with color formatting
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)

        color = PREFIX_COLORS.get(module_name.upper(), Colors.WHITE)

        class ColorFormatter(logging.Formatter):
            def format(self, record):
                timestamp = datetime.now().strftime("%H:%M:%S")
                level = record.levelname
                level_color = {
                    "DEBUG": Colors.GRAY,
                    "INFO": Colors.GREEN,
                    "WARNING": Colors.YELLOW,
                    "ERROR": Colors.RED,
                    "CRITICAL": Colors.RED + Colors.BOLD,
                }.get(level, Colors.WHITE)

                return (
                    f"{Colors.GRAY}{timestamp}{Colors.RESET} "
                    f"{color}{Colors.BOLD}[{module_name.upper()}]{Colors.RESET} "
                    f"{level_color}{record.getMessage()}{Colors.RESET}"
                )

        handler.setFormatter(ColorFormatter())
        logger.addHandler(handler)

    return logger
