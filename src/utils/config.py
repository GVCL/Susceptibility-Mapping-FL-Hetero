"""Configuration loading utilities shared across pipeline stages."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """
    Load a pipeline configuration file.

    Parameters
    ----------
    config_path : str or Path, optional
        Path to a YAML configuration file. Defaults to ``configs/default.yaml``
        at the project root.

    Returns
    -------
    dict
        Parsed configuration values, keyed by pipeline stage.

    Raises
    ------
    FileNotFoundError
        If ``config_path`` does not exist.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def get_section(config: dict[str, Any], section: str) -> dict[str, Any]:
    """
    Return an independent copy of one named section of a loaded configuration.

    Parameters
    ----------
    config : dict
        A configuration dictionary as returned by :func:`load_config`.
    section : str
        Top-level key to extract (e.g. ``"modeling"``).

    Returns
    -------
    dict
        The section's contents, or an empty dict if the section is absent.
    """
    return copy.deepcopy(config.get(section, {}))
