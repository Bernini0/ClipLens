"""Log to the terminal and to a file in the data folder."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

MAX_BYTES = 2_000_000
BACKUPS = 3


def setup(log_file: Path, console_level: int) -> None:
    """The file always gets every detail, so a problem can be looked up afterwards."""
    logger = logging.getLogger("cliplens")
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    console = logging.StreamHandler()
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file = RotatingFileHandler(log_file, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    except OSError as e:
        logger.warning("Cannot write the log file %s: %s", log_file, e.strerror)
        return
    log_file.chmod(0o600)  # holds names and summaries
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    logger.addHandler(file)
