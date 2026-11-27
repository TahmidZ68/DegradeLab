"""Structured logging configuration for DegradeLab."""

from __future__ import annotations

import logging

from rich.logging import RichHandler


def get_logger(name: str = "degradelab", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger with Rich terminal formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(rich_tracebacks=True, show_path=False)
        handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger
