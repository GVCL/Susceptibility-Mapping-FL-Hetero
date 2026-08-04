"""Diagnostics for missing (NoData / NaN) pixels in factor rasters."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask

from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def check_missing_pixels(raster_path: str | Path, shapefile_path: str | Path) -> tuple[int, int, int]:
    """
    Count missing (NoData or NaN) pixels within a shapefile boundary.

    Reprojects the shapefile to the raster's CRS if needed, then masks the
    raster to the boundary and flags pixels that are either float NaN or
    match the raster's declared NoData value.

    Parameters
    ----------
    raster_path : str or Path
        Path to the raster to inspect.
    shapefile_path : str or Path
        Path to a shapefile whose geometry defines the area of interest.

    Returns
    -------
    tuple[int, int, int]
        ``(missing_pixels, valid_pixels, total_pixels)`` inside the boundary.
    """
    logger.info("Checking for NoData pixels in '%s'", Path(raster_path).name)

    boundary = gpd.read_file(shapefile_path)

    with rasterio.open(raster_path) as src:
        logger.info("Raster CRS: %s", src.crs)
        logger.info("Declared NoData value: %s", src.nodata)
        logger.info("Raster bounds: %s", src.bounds)

        if boundary.crs != src.crs:
            logger.info("CRS mismatch; reprojecting shapefile to match raster")
            boundary = boundary.to_crs(src.crs)

        out_image, _ = mask(src, boundary.geometry, crop=True, filled=False)
        data = out_image[0]
        outside_boundary = out_image.mask[0]
        nodata = src.nodata

    missing_mask = np.isnan(data) & ~outside_boundary
    if nodata is not None:
        missing_mask |= np.isclose(data, nodata, atol=1e-3) & ~outside_boundary

    missing_pixels = int(np.sum(missing_mask))
    total_pixels = int(np.sum(~outside_boundary))
    valid_pixels = total_pixels - missing_pixels

    logger.info("Total pixels inside boundary: %d", total_pixels)
    logger.info("Missing pixels (NoData / NaN): %d", missing_pixels)
    logger.info("Valid pixels: %d", valid_pixels)

    if missing_pixels > 0:
        logger.warning("Found %d missing pixels inside the boundary", missing_pixels)
    else:
        logger.info("No missing pixels found inside the boundary")

    return missing_pixels, valid_pixels, total_pixels


def main() -> None:
    """Run the missing-pixel check on a single raster/boundary pair from the command line."""
    parser = argparse.ArgumentParser(description="Check a raster for missing pixels within a boundary.")
    parser.add_argument("raster_path", type=Path, help="Path to the raster to inspect.")
    parser.add_argument("shapefile_path", type=Path, help="Path to the boundary shapefile.")
    args = parser.parse_args()

    setup_logging()
    start = time.time()
    check_missing_pixels(args.raster_path, args.shapefile_path)
    logger.info("Total execution time: %.2f seconds", time.time() - start)


if __name__ == "__main__":
    main()
