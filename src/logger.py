"""
Centralized logging setup for TalentFlow AI.
Writes structured logs to BOTH terminal (stdout/stderr) and `logs/app.log` at the project root
with automatic directory creation and log rotation.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "app.log"

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Initializes root application logger (`talentflow`) writing to terminal and `logs/app.log`."""
    global _CONFIGURED
    root_logger = logging.getLogger("talentflow")
    if _CONFIGURED and root_logger.handlers:
        return root_logger

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    root_logger.setLevel(level)
    root_logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 1. File handler (`logs/app.log`, rotating at 5MB, 3 backups)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # 2. Console / terminal handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    _CONFIGURED = True
    root_logger.info("Logger initialized. Writing to %s", LOG_FILE)
    return root_logger


def get_logger(component: str) -> logging.Logger:
    """Returns a child logger under `talentflow.<component>`."""
    setup_logging()
    return logging.getLogger(f"talentflow.{component}")


def read_recent_logs(max_lines: int = 50) -> str:
    """Reads the latest `max_lines` lines from `logs/app.log` for display in Streamlit UI."""
    if not LOG_FILE.exists():
        return "(Chưa có file logs/app.log)"
    try:
        lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:]) if lines else "(File log đang trống)"
    except Exception as exc:
        return f"(Không đọc được file log: {exc})"
