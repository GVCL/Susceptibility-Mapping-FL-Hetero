"""Fill missing raster pixels using nearest-neighbor interpolation plus forward/backward fill.

Run after :mod:`src.preprocessing.nodata_to_nan` so gaps are already
represented as NaN.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.mask import mask
from scipy.spatial import cKDTree

from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def fill_missing_forward_backward(data: np.ndarray, outside_boundary: np.ndarray, nodata_value: float) -> np.ndarray:
    """
    Fill remaining NaN pixels with a raster-order forward pass then a backward pass.

    Used as a fallback for pixels nearest-neighbor interpolation could not
    reach. Any pixel still NaN after both passes is set to ``nodata_value``.

    Parameters
    ----------
    data : np.ndarray
        2D array to fill in place (a plain ndarray, not a masked array).
    outside_boundary : np.ndarray
        Boolean mask, True for pixels outside the area of interest that
        should be left untouched.
    nodata_value : float
        Value to assign to pixels that remain NaN after filling.

    Returns
    -------
    np.ndarray
        The filled array (same object as ``data``).
    """
    base = data.data if np.ma.isMaskedArray(data) else data
    rows, cols = base.shape

    # Forward fill: top-left -> bottom-right.
    for r in range(rows):
        for c in range(cols):
            if np.isnan(base[r, c]) and not outside_boundary[r, c]:
                if r > 0 and not np.isnan(base[r - 1, c]):
                    base[r, c] = base[r - 1, c]
                elif c > 0 and not np.isnan(base[r, c - 1]):
                    base[r, c] = base[r, c - 1]

    # Backward fill: bottom-right -> top-left.
    for r in reversed(range(rows)):
        for c in reversed(range(cols)):
            if np.isnan(base[r, c]) and not outside_boundary[r, c]:
                if r < rows - 1 and not np.isnan(base[r + 1, c]):
                    base[r, c] = base[r + 1, c]
                elif c < cols - 1 and not np.isnan(base[r, c + 1]):
                    base[r, c] = base[r, c + 1]

    leftover_nan = np.isnan(base)
    if np.any(leftover_nan):
        logger.warning("%d pixels remain NaN after ffill/bfill; marking as NoData", np.sum(leftover_nan))
        base[leftover_nan] = nodata_value

    return base


def fill_missing_nearest_neighbor(
    raster_path: str | Path,
    shapefile_path: str | Path,
    output_path: str | Path,
) -> Path:
    """
    Fill NaN/NoData pixels within a boundary using nearest-neighbor interpolation.

    Falls back to :func:`fill_missing_forward_backward` for any pixels the
    nearest-neighbor pass leaves unresolved.

    Parameters
    ----------
    raster_path : str or Path
        Raster with missing pixels to fill.
    shapefile_path : str or Path
        Shapefile defining the area of interest.
    output_path : str or Path
        Destination path for the filled raster.

    Returns
    -------
    Path
        Path to the written raster.
    """
    raster_path = Path(raster_path)
    output_path = Path(output_path)
    logger.info("Filling NaN pixels in '%s'", raster_path.name)

    boundary = gpd.read_file(shapefile_path)

    with rasterio.open(raster_path) as src:
        nodata_val = src.nodata
        meta = src.meta.copy()

        if boundary.crs != src.crs:
            boundary = boundary.to_crs(src.crs)

        out_image, _ = mask(src, boundary.geometry, crop=False, filled=False)
        data = out_image[0]
        outside_boundary = out_image.mask[0]

    missing_mask = np.isnan(data) & ~outside_boundary
    if nodata_val is not None:
        missing_mask |= np.isclose(data, nodata_val, atol=1e-3) & ~outside_boundary

    rows, cols = np.indices(data.shape)
    valid_rows, valid_cols = rows[~missing_mask], cols[~missing_mask]
    valid_values = data[~missing_mask]
    nan_rows, nan_cols = rows[missing_mask], cols[missing_mask]

    if len(nan_rows) == 0:
        logger.info("No NaN pixels to fill")
        filled_data = data
    else:
        tree = cKDTree(np.column_stack((valid_rows, valid_cols)))
        _, indices = tree.query(np.column_stack((nan_rows, nan_cols)))
        base = data.data if np.ma.isMaskedArray(data) else data
        base[missing_mask] = valid_values[indices]
        filled_data = base
        logger.info("Filled %d NaN pixels using nearest-neighbor interpolation", len(nan_rows))

    leftover_nan = np.isnan(filled_data)
    if np.any(leftover_nan):
        logger.warning("%d pixels remain after nearest-neighbor fill; applying forward/backward fill", np.sum(leftover_nan))
        filled_data = fill_missing_forward_backward(filled_data, outside_boundary, nodata_val)

    leftover_nan = np.isnan(filled_data)
    if np.any(leftover_nan):
        logger.warning("%d pixels remain NaN after all filling; marking as NoData", np.sum(leftover_nan))
        filled_data[leftover_nan] = nodata_val

    meta.update(dtype=rasterio.float64, nodata=nodata_val)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **meta) as dst:
        dst.write(filled_data.astype(np.float64), 1)

    logger.info("Saved filled raster to '%s'", output_path)
    return output_path


def main() -> None:
    """Run nearest-neighbor gap filling on a single raster using paths from the pipeline config."""
    parser = argparse.ArgumentParser(description="Fill missing raster pixels via nearest-neighbor interpolation.")
    parser.add_argument("raster_path", type=Path, help="Raster to fill.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    parser.add_argument(
        "--output", type=Path, default=None, help="Output raster path (defaults under preprocessing.nan_filled_factor_root)."
    )
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "preprocessing")
    output_path = args.output or Path(config["nan_filled_factor_root"]) / args.raster_path.name

    start = time.time()
    fill_missing_nearest_neighbor(args.raster_path, config["boundary_shapefile"], output_path)
    logger.info("Total execution time: %.2f seconds", time.time() - start)


if __name__ == "__main__":
    main()
