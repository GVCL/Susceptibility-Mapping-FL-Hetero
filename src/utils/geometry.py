"""Small GeoPandas compatibility helpers."""

from __future__ import annotations

import geopandas as gpd
from shapely.geometry.base import BaseGeometry


def union_all(gdf: gpd.GeoDataFrame) -> BaseGeometry:
    """
    Return the union of all geometries in a GeoDataFrame.

    Prefers the ``union_all`` method added in newer GeoPandas releases,
    falling back to the deprecated ``unary_union`` property for older ones.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input geometries to union.

    Returns
    -------
    shapely.geometry.base.BaseGeometry
        The unioned geometry.
    """
    try:
        return gdf.geometry.union_all()
    except AttributeError:
        return gdf.geometry.unary_union
