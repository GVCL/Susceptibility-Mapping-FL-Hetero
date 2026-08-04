"""Automatic detection of candidate model factors from a labeled points table."""

from __future__ import annotations

import logging
import re

import geopandas as gpd

logger = logging.getLogger(__name__)

_ONE_HOT_SUFFIX_PATTERN = re.compile(r"([a-zA-Z_]+)\d+$")


def detect_available_factors(gdf: gpd.GeoDataFrame) -> dict[str, str]:
    """
    Detect candidate model factors from a GeoDataFrame's columns.

    Continuous columns are treated as individual factors. One-hot encoded
    categorical columns (e.g. ``Litho1``, ``Litho2``) are collapsed to their
    shared prefix (``Litho``) so each categorical group counts as one factor.

    Parameters
    ----------
    gdf : GeoDataFrame
        Points table with factor columns (and a ``geometry`` column to ignore).

    Returns
    -------
    dict[str, str]
        Mapping from a 1-based selection number (as a string) to factor name,
        sorted alphabetically by factor name.
    """
    factor_names = set()

    for column in gdf.columns:
        if column.lower() == "geometry":
            continue
        one_hot_match = _ONE_HOT_SUFFIX_PATTERN.match(column)
        factor_names.add(one_hot_match.group(1) if one_hot_match else column)

    available_factors = {str(i + 1): factor for i, factor in enumerate(sorted(factor_names))}

    logger.info("Available factors detected in data:")
    for key, factor in available_factors.items():
        logger.info("%s: %s", key, factor)

    return available_factors
