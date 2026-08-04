"""Shared logging setup for pipeline command-line scripts."""

from __future__ import annotations

import logging


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure root logging output for command-line pipeline scripts.

    Kept centralized so every stage reports progress in a consistent format
    instead of each script rolling its own ``print`` statements.

    Parameters
    ----------
    level : int, optional
        Minimum log level to emit. Defaults to ``logging.INFO``.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
